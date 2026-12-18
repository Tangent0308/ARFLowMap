"""Comprehensive numerical & GPU smoke tests for AR Video MeanFlow implementation.

Covers:
  1. Synthetic curved ODE convergence test validating `sample_meanflow_times`,
     `compute_fd_meanflow_target`, and `adaptive_meanflow_loss` against RK4 ground truth.
  2. Real Wan2.1-1.3B step-0 identity check (`u_theta(x, r, s) == v_phi(x, s)`) and
     full gradient-flow verification across `r_time_embed`, `text_embedding`, `blocks`, and `head`
     under BF16 autocast + `use_reentrant=False` gradient checkpointing + Motion-Aware Guidance.
  3. Stage 2 deterministic jump source-state check (`build_sf_meanflow_source_states`).

Usage:
    /opt/tiger/arflowmap_venv/bin/python tests/test_meanflow_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_flowmap.guidance.guided_teacher import GuidedARTeacher
from ar_flowmap.losses.meanflow_loss import (
    adaptive_meanflow_loss,
    build_sf_meanflow_source_states,
    compute_fd_meanflow_target,
    compute_meanflow_chunk_loss,
    sample_meanflow_times,
)
from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
)
from ar_flowmap.models.meanflow_policy import MeanFlowStudent
from ar_flowmap.models.uncertainty_head import UncertaintyHead, UncertaintyNormalizer


def test_1_synthetic_ode_convergence(device: torch.device) -> None:
    """Verify FD MeanFlow loss + adaptive weighting converges to exact RK4 average velocity."""
    print("=== [Test 1] Synthetic Curved ODE Convergence ===")
    torch.manual_seed(0)

    # Curved ODE: dx/dt = v(x, t) = A x + b0 + 2 * b1 * t  (non-trivial state + time curvature)
    dim = 4
    A = torch.tensor(
        [
            [-0.4, 0.3, 0.0, 0.1],
            [-0.3, -0.2, 0.2, 0.0],
            [0.0, -0.2, -0.3, 0.25],
            [-0.1, 0.0, -0.25, -0.35],
        ],
        device=device,
        dtype=torch.float32,
    )
    b0 = torch.tensor([0.5, -0.3, 0.2, -0.4], device=device, dtype=torch.float32)
    b1 = torch.tensor([-0.6, 0.8, -0.5, 0.7], device=device, dtype=torch.float32)

    def v_true(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x @ A.T + b0 + 2.0 * t.unsqueeze(-1) * b1

    @torch.no_grad()
    def rk4_avg_velocity(x_s: torch.Tensor, r: torch.Tensor, s: torch.Tensor, n_steps: int = 32) -> torch.Tensor:
        x = x_s.clone()
        dt = (s - r) / float(n_steps)
        t = s.clone()
        for _ in range(n_steps):
            k1 = v_true(x, t)
            k2 = v_true(x - 0.5 * dt.unsqueeze(-1) * k1, t - 0.5 * dt)
            k3 = v_true(x - 0.5 * dt.unsqueeze(-1) * k2, t - 0.5 * dt)
            k4 = v_true(x - dt.unsqueeze(-1) * k3, t - dt)
            x = x - (dt.unsqueeze(-1) / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t = t - dt
        sr = (s - r).unsqueeze(-1)
        is_eq = sr < 1e-6
        return torch.where(is_eq, v_true(x_s, s), (x_s - x) / sr.clamp(min=1e-6))

    net = nn.Sequential(
        nn.Linear(dim + 2, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, dim),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)

    def eval_net(x: torch.Tensor, r: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, s.unsqueeze(-1), (s - r).unsqueeze(-1)], dim=-1)
        return net(inp)

    # Fixed evaluation batch
    x_eval = torch.randn(512, dim, device=device)
    s_eval, r_eval, _, _ = sample_meanflow_times(512, shift=1.0, ratio_r_eq_s=0.0, device=device)
    u_gt_eval = rk4_avg_velocity(x_eval, r_eval, s_eval)

    with torch.no_grad():
        init_mse = (eval_net(x_eval, r_eval, s_eval) - u_gt_eval).pow(2).mean().item()

    for step in range(1, 801):
        x_s = torch.randn(256, dim, device=device)
        sig_s, sig_r, sig_t, is_diag = sample_meanflow_times(
            256, shift=1.0, ratio_r_eq_s=0.25, fd_step_u=1.0 / 32.0, device=device
        )
        v_star = v_true(x_s, sig_s)
        x_tilde_t = x_s - (sig_s - sig_t).unsqueeze(-1) * v_star

        u_pred = eval_net(x_s, sig_r, sig_s)
        with torch.no_grad():
            u_next = eval_net(x_tilde_t, sig_r, sig_t)
        u_target = compute_fd_meanflow_target(v_star, u_pred, u_next, sig_s, sig_r, sig_t, is_diag)
        loss, _ = adaptive_meanflow_loss(u_pred, u_target, adaptive_p=1.0, adaptive_c=1e-3)

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_mse = (eval_net(x_eval, r_eval, s_eval) - u_gt_eval).pow(2).mean().item()
        # Also test 1-step jump accuracy from s=1 -> r=0 vs RK4 exact x_0
        s1 = torch.ones(256, device=device)
        r0 = torch.zeros(256, device=device)
        x1 = torch.randn(256, dim, device=device)
        x0_pred = x1 - eval_net(x1, r0, s1)
        x0_gt = x1 - rk4_avg_velocity(x1, r0, s1)
        jump_mse = (x0_pred - x0_gt).pow(2).mean().item()

    print(f"  init_mse={init_mse:.5f} -> final_mse={final_mse:.6f}, 1-step jump_mse={jump_mse:.6f}")
    assert final_mse < 5e-3, f"MeanFlow ODE test failed to converge: final_mse={final_mse}"
    assert jump_mse < 1e-2, f"MeanFlow 1-step jump error too high: jump_mse={jump_mse}"
    print("  [PASS] Test 1 passed!")


def test_2_real_wan_identity_and_grads(device: torch.device) -> None:
    """Verify real Wan2.1-1.3B step-0 identity, full gradient flow, and Stage 2 deterministic jump."""
    print("=== [Test 2] Real Wan2.1-1.3B Step-0 Identity, Gradients & Stage 2 Jump ===")
    wan_dir = PROJECT_ROOT / "assets/wan_models/Wan2.1-T2V-1.3B"
    teacher_ckpt = PROJECT_ROOT / "assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt"
    unc_path = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"
    neg_path = PROJECT_ROOT / "assets/prompts/wan_neg_embed.pt"

    teacher_model = load_causal_wan_model(wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=3, dtype=torch.bfloat16)
    teacher_model.to(device).eval().requires_grad_(False)
    teacher = CausalWanFlowWrapper(teacher_model)

    unc_ckpt = torch.load(str(unc_path), map_location="cpu", weights_only=True)
    unc_head = UncertaintyHead(dim=1536, num_heads=12, ffn_ratio=4.0, use_time_cond=True)
    unc_head.load_state_dict(unc_ckpt["head_state_dict"])
    unc_head.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    unc_norm = UncertaintyNormalizer(
        num_chunks=7,
        num_noise_levels=len(unc_ckpt["normalizer_stats"]["noise_grid"]),
        u_bar=float(unc_ckpt["normalizer_stats"]["u_bar"]),
        sigma_u=float(unc_ckpt["normalizer_stats"]["sigma_u"]),
    ).to(device)
    unc_norm.load_stats(unc_ckpt["normalizer_stats"])

    guided_teacher = GuidedARTeacher(
        teacher=teacher,
        uncertainty_head=unc_head,
        uncertainty_normalizer=unc_norm,
        skip_block_idx=10,
        guidance_mode="motion_aware",
        w_scale=5.0,
        gamma_scale=1.0,
    )

    student_backbone = load_causal_wan_model(wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=3, dtype=torch.float32)
    student_backbone.enable_gradient_checkpointing()
    student_backbone.checkpoint_every = 1
    student_backbone.to(device)
    student = MeanFlowStudent(CausalWanFlowWrapper(student_backbone), shift=6.0, cond_mode="delta").to(device)

    neg_emb = torch.load(str(neg_path), map_location="cpu", weights_only=True).to(device=device, dtype=torch.bfloat16)
    pos_emb = neg_emb.clone()

    hist_seq_len = 6 * 3 * 1560
    s_kv = allocate_kv_cache(1, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    s_ca = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
    t_kv_pos = allocate_kv_cache(1, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    t_ca_pos = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
    t_kv_neg = allocate_kv_cache(1, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    t_ca_neg = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    # Populate chunk 0 history so chunk 1 has active causal KV context
    x0_c0 = torch.randn((1, 3, 16, 60, 104), device=device, dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        student.backbone.cache_clean_chunk(x0_c0, pos_emb, s_kv, s_ca, current_start_frame=0)
        teacher.cache_clean_chunk(x0_c0, pos_emb, t_kv_pos, t_ca_pos, current_start_frame=0)
        teacher.cache_clean_chunk(x0_c0, neg_emb, t_kv_neg, t_ca_neg, current_start_frame=0)

    # (a) Exact step-0 identity check:
    #   1) Same-precision (FP32 master weights under bf16 autocast): u_theta(s=0.92, r=0) == backbone(s=0.92) bit-for-bit
    #   2) Cross-dtype vs bf16 teacher: matches within normal 30-layer bf16/fp32 tolerance
    x_s = torch.randn((1, 3, 16, 60, 104), device=device, dtype=torch.float32)
    s_1 = torch.tensor([0.92], device=device, dtype=torch.float32)
    r_0 = torch.tensor([0.0], device=device, dtype=torch.float32)
    student.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        u_init = student(x_s, s_1, r_0, pos_emb, s_kv, None, current_start_frame=3)
        v_same = student.backbone.forward_chunk_readonly_kv(x_s, s_1, pos_emb, s_kv, None, current_start_frame=3)
        v_teach = teacher.forward_chunk_readonly_kv(x_s, s_1, pos_emb, t_kv_pos, None, current_start_frame=3)
    exact_diff = (u_init.float() - v_same.float()).abs().max().item()
    bf16_mean_diff = (u_init.float() - v_teach.float()).abs().mean().item()
    print(f"  Step-0 identity exact_diff(same dtype) = {exact_diff:.6e}, mean_diff(vs bf16 teacher) = {bf16_mean_diff:.6e}")
    assert exact_diff == 0.0, f"Step-0 zero-init identity broken: exact_diff={exact_diff}"
    assert bf16_mean_diff < 2e-2, f"Unexpected divergence from bf16 teacher: {bf16_mean_diff}"

    # (b) Full gradient check under BF16 autocast + checkpointing + Motion-Aware Guidance
    student.train()
    student.zero_grad(set_to_none=True)
    sig_s = torch.tensor([0.85], device=device, dtype=torch.float32)
    sig_r = torch.tensor([0.20], device=device, dtype=torch.float32)
    sig_t = torch.tensor([0.82], device=device, dtype=torch.float32)
    is_diag = torch.tensor([False], device=device)

    metrics = compute_meanflow_chunk_loss(
        student=student,
        guided_teacher=guided_teacher,
        chunk_idx=1,
        x_s=x_s,
        sigma_s=sig_s,
        sigma_r=sig_r,
        sigma_t=sig_t,
        is_diag=is_diag,
        pos_embeds=pos_emb,
        neg_embeds=neg_emb,
        student_kv=s_kv,
        student_ca=None,
        teacher_kv_pos=t_kv_pos,
        teacher_ca_pos=t_ca_pos,
        teacher_kv_neg=t_kv_neg,
        teacher_ca_neg=t_ca_neg,
        chunk_frames=3,
        adaptive_p=1.0,
        adaptive_c=1e-3,
        backward_scale=1.0,
        sync_on_last=True,
    )
    print(f"  Chunk 1 loss metrics: {metrics}")

    # Verify EVERY trainable parameter received a finite gradient (critical for DDP find_unused_parameters=False!)
    missing_grads = []
    nonfinite_grads = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing_grads.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite_grads.append(name)

    r_g0 = student.r_time_embed.mlp[0].weight.grad.norm().item()
    r_g2 = student.r_time_embed.mlp[2].weight.grad.norm().item()
    print(f"  Missing grads: {len(missing_grads)}, Non-finite grads: {len(nonfinite_grads)}")
    print(f"  r_time_embed grad norms: layer0={r_g0:.4e}, layer2={r_g2:.4e}")
    assert len(missing_grads) == 0, f"Unused trainable parameters (would break DDP!): {missing_grads[:10]}"
    assert len(nonfinite_grads) == 0, f"Non-finite gradients: {nonfinite_grads[:10]}"
    assert r_g2 > 0.0, "Zero-init output layer of r_time_embed received zero gradient!"

    # (c) Stage 2 deterministic jump source-state check (no re-noising!)
    student.eval()
    noise_c1 = torch.randn((1, 3, 16, 60, 104), device=device, dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x0_c1, sampler_states = student.sample_chunk(
            noise_c1, pos_emb, s_kv, s_ca, current_start_frame=3, num_steps=4, return_sampler_states=True
        )
    assert len(sampler_states) == 4
    s_query = torch.tensor([0.80], device=device, dtype=torch.float32)  # between s_2=0.857 and s_3=0.667
    x_s_sf = build_sf_meanflow_source_states(
        student_mod=student,
        sampler_states=sampler_states,
        sigma_s=s_query,
        prompt_embeds=pos_emb,
        student_kv=s_kv,
        student_ca=s_ca,
        start_frame=3,
    )
    assert x_s_sf.shape == noise_c1.shape and torch.isfinite(x_s_sf).all()
    print(f"  Stage 2 deterministic jump x_s_sf shape={tuple(x_s_sf.shape)}, std={x_s_sf.std().item():.4f}")
    print("  [PASS] Test 2 passed!")


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_1_synthetic_ode_convergence(dev)
    if torch.cuda.is_available():
        test_2_real_wan_identity_and_grads(dev)
    print("=== ALL UNIT TESTS PASSED ===")
