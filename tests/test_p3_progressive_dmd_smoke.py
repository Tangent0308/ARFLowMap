"""Unit & GPU smoke tests for P3 Progressive Distillation (16-step pi-Flow -> 4-step SF-DMD, Scheme A).

Verifies:
  1. Mathematical exactness: chunk-by-chunk surrogate DMD backprop produces identical parameter
     gradients to full-video `0.5 * mse(x_hat_0, sg[x_hat_0 - grad])` backprop (< 1e-6).
  2. Real Wan2.1-T2V-1.3B bidirectional score wrapper (`BidirWanScoreWrapper`) + real PiFlowStudent
     `jump_range` forward/backward: 0 missing grads and 0 non-finite grads on both student & fake_score.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_flowmap.losses.dmd_loss import (
    compute_dmd_x0_gradient,
    compute_fake_score_loss,
    compute_piflow_dmd_generator_step,
)
from ar_flowmap.models.bidir_wan_score import BidirWanScoreWrapper, load_bidir_wan_model
from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
)
from ar_flowmap.models.piflow_policy import PiFlowStudent
from ar_flowmap.trainers.stage2_piflow_dmd import rollout_piflow_with_step_inputs


def test_1_surrogate_dmd_gradient_exactness() -> None:
    """Prove chunk-by-chunk surrogate `(-dx_k * g_c).sum() / N` == full-video DMD autograd."""
    print("=== [Test 1] Exactness of Chunk-by-Chunk Surrogate DMD Gradient ===")
    torch.manual_seed(0)
    num_chunks, c_frames, ch = 3, 2, 4
    net = nn.Linear(ch, ch)

    # 4-step deterministic additive rollout x0 = x_noise - sum_{k=0..3} dx_k, grad ONLY at k*=2
    x_noise = torch.randn(1, num_chunks * c_frames, ch)
    k_star = 2
    g_dmd = torch.randn_like(x_noise)

    # (a) Reference: full-video graph with straight-through detached steps != k_star
    net.zero_grad()
    chunks_ref = []
    step_inputs = []
    for c in range(num_chunks):
        x = x_noise[:, c * c_frames : (c + 1) * c_frames]
        c_steps = []
        for k in range(4):
            c_steps.append(x.detach().clone())
            if k == k_star:
                dx = net(x.detach())
                x = x.detach() - dx
            else:
                with torch.no_grad():
                    dx = net(x)
                x = x - dx.detach()
        chunks_ref.append(x)
        step_inputs.append(c_steps)
    x_hat_ref = torch.cat(chunks_ref, dim=1)
    loss_ref = 0.5 * F.mse_loss(x_hat_ref, (x_hat_ref - g_dmd).detach())
    loss_ref.backward()
    ref_w_grad = net.weight.grad.clone()
    ref_b_grad = net.bias.grad.clone()

    # (b) Chunk-by-chunk surrogate
    net.zero_grad()
    total_numel = float(x_hat_ref.numel())
    for c in range(num_chunks):
        g_c = g_dmd[:, c * c_frames : (c + 1) * c_frames]
        dx_live = net(step_inputs[c][k_star])
        ((-dx_live * g_c).sum() / total_numel).backward()

    w_diff = (net.weight.grad - ref_w_grad).abs().max().item()
    b_diff = (net.bias.grad - ref_b_grad).abs().max().item()
    print(f"  max_abs_grad_diff: weight={w_diff:.3e}, bias={b_diff:.3e}")
    assert w_diff < 1e-6 and b_diff < 1e-6, f"Surrogate mismatch: w={w_diff}, b={b_diff}"
    print("  [PASS] Test 1 passed!")


def test_2_real_wan_dmd_step_and_grads() -> None:
    """Verify real 1.3B Bidirectional Real/Fake Score + PiFlowStudent 4-NFE SF-DMD gradient flow."""
    print("=== [Test 2] Real Wan2.1-1.3B Bidir Score + PiFlowStudent 4-NFE SF-DMD Gradients ===")
    device = torch.device("cuda:0")
    wan_dir = PROJECT_ROOT / "assets/wan_models/Wan2.1-T2V-1.3B"
    teacher_ckpt = PROJECT_ROOT / "assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt"
    neg_emb = torch.load(str(PROJECT_ROOT / "assets/prompts/wan_neg_embed.pt"), map_location="cpu", weights_only=True).to(device, dtype=torch.bfloat16)
    pos_emb = neg_emb.clone()

    # Load frozen real score (bf16) and trainable fake score (fp32 + checkpointing)
    real_score = BidirWanScoreWrapper(load_bidir_wan_model(wan_dir, dtype=torch.bfloat16).to(device).eval().requires_grad_(False))
    fake_score = BidirWanScoreWrapper(load_bidir_wan_model(wan_dir, dtype=torch.float32, gradient_checkpointing=True).to(device).train())

    # Load trainable PiFlowStudent (fp32 + checkpointing)
    sb = load_causal_wan_model(wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=3, dtype=torch.float32)
    sb.enable_gradient_checkpointing()
    sb.checkpoint_every = 1
    sb.to(device)
    student = PiFlowStudent(CausalWanFlowWrapper(sb), num_intervals=128, shift=6.0).to(device, dtype=torch.float32)

    hist_seq_len = 6 * 3 * 1560
    s_kv = allocate_kv_cache(1, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    s_ca = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    # 1. 4-NFE deterministic rollout
    noise = torch.randn((1, 21, 16, 60, 104), device=device, dtype=torch.float32)
    student.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_hat_0, step_inputs = rollout_piflow_with_step_inputs(student, noise, pos_emb, s_kv, s_ca, num_steps=4)
    assert x_hat_0.shape == (1, 21, 16, 60, 104) and len(step_inputs) == 7 and len(step_inputs[0]) == 4

    # 2. DMD gradient from bidirectional 1.3B real & fake scores
    dmd_grad, dmd_m = compute_dmd_x0_gradient(
        x_hat_0, real_score, fake_score, pos_emb, neg_emb, real_cfg_scale=4.0, shift=5.0
    )
    print(f"  DMD grad metrics: {dmd_m}")
    assert torch.isfinite(dmd_grad).all()

    # 3. Generator chunk-by-chunk backprop
    student.train()
    student.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        student.backbone.cache_clean_video_prefix(x_hat_0, pos_emb, s_kv, s_ca, num_chunks_to_cache=6, chunk_frames=3)
    compute_piflow_dmd_generator_step(
        student_ddp=student,
        x_hat_0=x_hat_0,
        step_inputs_by_chunk=step_inputs,
        dmd_grad_x0=dmd_grad,
        pos_embeds=pos_emb,
        student_kv=s_kv,
        backward_scale=1.0,
        sync_on_last=True,
    )
    miss_s = [n for n, p in student.named_parameters() if p.requires_grad and p.grad is None]
    bad_s = [n for n, p in student.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    head_gnorm = student.policy_head.weight.grad.norm().item()
    print(f"  Student grads: missing={len(miss_s)}, nonfinite={len(bad_s)}, policy_head.weight.grad_norm={head_gnorm:.4e}")
    assert len(miss_s) == 0 and len(bad_s) == 0 and head_gnorm > 0.0

    # 4. Fake score critic flow-matching update
    fake_score.zero_grad(set_to_none=True)
    c_loss = compute_fake_score_loss(fake_score, x_hat_0, pos_emb, shift=5.0, backward_scale=1.0, sync_on_last=True)
    miss_f = [n for n, p in fake_score.named_parameters() if p.requires_grad and p.grad is None]
    bad_f = [n for n, p in fake_score.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  FakeScore critic_loss={c_loss:.5f}, missing={len(miss_f)}, nonfinite={len(bad_f)}, peak_mem={mem_gb:.1f}GB")
    assert len(miss_f) == 0 and len(bad_f) == 0
    print("  [PASS] Test 2 passed!")


if __name__ == "__main__":
    test_1_surrogate_dmd_gradient_exactness()
    if torch.cuda.is_available():
        test_2_real_wan_dmd_step_and_grads()
    print("=== ALL P3 UNIT TESTS PASSED ===")
