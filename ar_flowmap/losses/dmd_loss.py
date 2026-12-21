"""Self-Forcing Distribution Matching Distillation (SF-DMD) losses for deterministic 4-NFE PiFlowStudent.

Implements Scheme A (Progressive 16-step pi-Flow -> 4-step SF-DMD):
  1. `compute_dmd_x0_gradient`: Bidirectional Real Score (with CFG) vs Online Fake Score gradient
     (DMD Eq. 7 & Eq. 8, matching Causal-Forcing `model/dmd.py`).
  2. `compute_fake_score_loss`: Bidirectional flow-matching MSE loss training online Fake Score
     on student's 4-NFE deterministic rollout `x_hat_0`.
  3. `compute_piflow_dmd_generator_step`: Exact on-policy 4-NFE deterministic rollout + exact
     chunk-by-chunk surrogate gradient backprop (peak activation memory = 1 chunk only!), with
     optional lightweight pi-Flow trajectory anchor (`lambda_fm > 0`) to preserve sample diversity.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ar_flowmap.utils.sdpa_patch import warp_t


@torch.no_grad()
def compute_dmd_x0_gradient(
    x_hat_0: torch.Tensor,
    real_score,
    fake_score,
    pos_embeds: torch.Tensor,
    neg_embeds: torch.Tensor,
    real_cfg_scale: float = 4.0,
    fake_cfg_scale: float = 1.0,
    shift: float = 5.0,
    min_u: float = 0.02,
    max_u: float = 0.98,
    normalize_grad: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact normalized DMD gradient w.r.t. generated clean video x_hat_0 [B, F, C, H, W].

    Note on CFG scale convention:
      Standard CFG: x0_real = x0_uncond + real_cfg_scale * (x0_cond - x0_uncond).
      `real_cfg_scale = 4.0` equals Causal-Forcing's `real_guidance_scale = 3.0` (1 + 3 = 4).
      `fake_cfg_scale = 1.0` equals Causal-Forcing's `fake_guidance_scale = 0.0` (pure cond).

    Returns:
      grad_x0: Tensor [B, F, C, H, W] (float32, detached), representing d(L_DMD)/d(x_hat_0) BEFORE
               1/numel scaling (i.e. raw `grad = (x0_fake - x0_real) / normalizer`).
      metrics: dict with `dmd_grad_abs_mean` and `dmd_sigma`.
    """
    b = x_hat_0.shape[0]
    device = x_hat_0.device
    x0 = x_hat_0.detach().float()

    u = torch.empty((b,), device=device, dtype=torch.float32).uniform_(min_u, max_u)
    sigma = warp_t(u, shift=shift).clamp(min=0.02, max=0.98)
    sig_5d = sigma.view(b, 1, 1, 1, 1)
    eps = torch.randn_like(x0)
    x_t = (1.0 - sig_5d) * x0 + sig_5d * eps

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        # 1. Fake score x0 prediction
        _, x0_fake_cond = fake_score.predict_x0(x_t, sigma, pos_embeds)
        if fake_cfg_scale != 1.0:
            _, x0_fake_uncond = fake_score.predict_x0(x_t, sigma, neg_embeds)
            x0_fake = x0_fake_uncond + fake_cfg_scale * (x0_fake_cond - x0_fake_uncond)
        else:
            x0_fake = x0_fake_cond

        # 2. Real score x0 prediction with CFG
        _, x0_real_cond = real_score.predict_x0(x_t, sigma, pos_embeds)
        if real_cfg_scale != 1.0:
            _, x0_real_uncond = real_score.predict_x0(x_t, sigma, neg_embeds)
            x0_real = x0_real_uncond + real_cfg_scale * (x0_real_cond - x0_real_uncond)
        else:
            x0_real = x0_real_cond

    # 3. DMD Eq. (7) & Eq. (8) normalized gradient
    grad = x0_fake.float() - x0_real.float()
    if normalize_grad:
        normalizer = (x0 - x0_real.float()).abs().mean(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
        grad = grad / normalizer
    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0).detach()

    # Pseudo-loss value equal to 0.5 * mean((x0 - (x0 - grad))^2) = 0.5 * mean(grad^2)
    pseudo_loss = 0.5 * grad.pow(2).mean().item()
    return grad, {
        "dmd_pseudo_loss": pseudo_loss,
        "dmd_grad_abs": grad.abs().mean().item(),
        "dmd_sigma": sigma.mean().item(),
    }


def compute_fake_score_loss(
    fake_score_model,
    rollout_latents: torch.Tensor,
    pos_embeds: torch.Tensor,
    shift: float = 5.0,
    min_u: float = 0.02,
    max_u: float = 0.98,
    backward_scale: Optional[float] = None,
    sync_on_last: bool = True,
) -> float:
    """Train bidirectional Fake Score via full-video flow matching on detached student rollout x_hat_0."""
    x0 = rollout_latents.detach().float()
    b = x0.shape[0]
    device = x0.device

    u = torch.empty((b,), device=device, dtype=torch.float32).uniform_(min_u, max_u)
    sigma = warp_t(u, shift=shift).clamp(min=0.02, max=0.98)
    sig_5d = sigma.view(b, 1, 1, 1, 1)
    eps = torch.randn_like(x0)
    x_t = (1.0 - sig_5d) * x0 + sig_5d * eps
    v_target = eps - x0

    has_no_sync = hasattr(fake_score_model, "no_sync")
    sync_ctx = nullcontext() if (not has_no_sync or sync_on_last) else fake_score_model.no_sync()
    with sync_ctx:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = fake_score_model(x_t, sigma, pos_embeds)
        loss = F.mse_loss(v_pred.float(), v_target.float())
        if backward_scale is not None:
            (loss * backward_scale).backward()
    return float(loss.item())


def compute_piflow_dmd_generator_step(
    student_ddp,
    x_hat_0: torch.Tensor,
    step_inputs_by_chunk: List[List[Tuple[int, int, torch.Tensor]]],
    dmd_grad_x0: torch.Tensor,
    pos_embeds: torch.Tensor,
    student_kv: List[Dict[str, torch.Tensor]],
    chunk_frames: int = 3,
    backward_scale: float = 1.0,
    sync_on_last: bool = True,
    step_selection: str = "per_chunk_random",
    fixed_step_idx: Optional[int] = None,
    # Optional lightweight pi-Flow anchor (lambda_fm > 0) to prevent DMD mode collapse
    lambda_fm: float = 0.0,
    guided_teacher=None,
    neg_embeds: Optional[torch.Tensor] = None,
    teacher_kv_pos=None,
    teacher_ca_pos=None,
    teacher_kv_neg=None,
    teacher_ca_neg=None,
) -> Dict[str, float]:
    """Backpropagate exact SF-DMD gradient chunk-by-chunk into deterministic 4-NFE PiFlowStudent.

    Mathematical equivalence to full-video backprop:
      For deterministic 4-step pi-Flow on chunk c:
          x_hat_0^c = x_noise^c - sum_{k=0}^{3} dx_k^c
      Selecting one step k* with live gradient (and detaching the remaining 3 steps):
          d(x_hat_0^c) / d(theta) = - d(dx_{k*}^c) / d(theta)
      Since L_DMD = 0.5 * mean((x_hat_0 - sg[x_hat_0 - grad])^2), its exact partial derivative is:
          d(L_DMD) / d(x_hat_0^c) = dmd_grad_x0^c / numel(x_hat_0)
      Therefore backpropagating `(-dx_{k*}^c * dmd_grad_x0^c).sum() / numel(x_hat_0)` per chunk
      yields the EXACT full-video DMD gradient while bounding peak activation VRAM to 1 single chunk!
    """
    student_mod = student_ddp.module if hasattr(student_ddp, "module") else student_ddp
    taus = student_mod.taus.to(device=x_hat_0.device, dtype=torch.float32)
    b = x_hat_0.shape[0]
    num_chunks = len(step_inputs_by_chunk)
    num_steps = len(step_inputs_by_chunk[0])
    total_numel = float(x_hat_0.numel())
    has_no_sync = hasattr(student_ddp, "no_sync")

    # Decide which rollout step k* in {0..num_steps-1} receives gradients for each chunk
    if fixed_step_idx is not None:
        chosen_steps = [int(fixed_step_idx)] * num_chunks
    elif step_selection == "same_across_chunks":
        k_shared = int(torch.randint(0, num_steps, (1,)).item())
        chosen_steps = [k_shared] * num_chunks
    else:
        # Random step per chunk (ensures all 4 head segments get covered across chunks within 1 video!)
        chosen_steps = [int(torch.randint(0, num_steps, (1,)).item()) for _ in range(num_chunks)]

    fm_loss_acc = 0.0
    fm_count = 0

    for c in range(num_chunks):
        f0 = c * chunk_frames
        k_star = chosen_steps[c]
        grid_b, grid_a, x_in = step_inputs_by_chunk[c][k_star]
        sigma_b = taus[grid_b].expand(b)
        g_chunk = dmd_grad_x0[:, f0 : f0 + chunk_frames].detach().float()

        is_last_chunk = (c == num_chunks - 1)
        sync_ctx = nullcontext() if (not has_no_sync or (sync_on_last and is_last_chunk)) else student_ddp.no_sync()

        with sync_ctx:
            start_t = torch.full((b,), grid_b, device=x_hat_0.device, dtype=torch.long)
            end_t = torch.full((b,), grid_a, device=x_hat_0.device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1. Single live-gradient DDP forward executing backbone + fused 32-interval jump inside student_ddp!
                dx_live, x_tok, e_head, grid_sizes = student_ddp(
                    noisy_chunk=x_in,
                    sigma=sigma_b,
                    prompt_embeds=pos_embeds,
                    kv_cache=student_kv,
                    crossattn_cache=None,  # Keep None so text_embedding & cross_attn K/V receive gradients!
                    current_start_frame=f0,
                    jump_range=(start_t, end_t),
                )

                # Optional lightweight pi-Flow anchor on a random interval j in [grid_a, grid_b - 1]
                fm_sub_loss = None
                if lambda_fm > 0.0 and guided_teacher is not None:
                    j_idx = torch.randint(grid_a, grid_b, (b,), device=x_hat_0.device, dtype=torch.long)
                    pi_pred = student_mod.policy_head.predict_interval_velocity(x_tok, e_head, grid_sizes, j_idx)
                    with torch.no_grad():
                        dx_mid = student_mod.policy_head.integrate_delta_x(
                            x_tok.detach(), e_head.detach(), grid_sizes,
                            start_idx=start_t, end_idx=j_idx, end_fraction=0.5,
                        )
                        x_mid = (x_in.float() - dx_mid).detach()
                        sig_mid = 0.5 * (taus[j_idx] + taus[j_idx + 1])
                        v_star = guided_teacher.predict_guided_chunk(
                            noisy_chunk=x_mid,
                            sigma=sig_mid,
                            chunk_idx=c,
                            pos_embeds=pos_embeds,
                            neg_embeds=neg_embeds,
                            kv_cache_pos=teacher_kv_pos,
                            ca_cache_pos=teacher_ca_pos,
                            kv_cache_neg=teacher_kv_neg,
                            ca_cache_neg=teacher_ca_neg,
                            chunk_frames=chunk_frames,
                            return_components=False,
                        ).detach()

            # 2. Surrogate DMD loss & backward strictly OUTSIDE autocast (required for use_reentrant=False)!
            surrogate_dmd = (-dx_live.float() * g_chunk).sum() / total_numel
            total_chunk_obj = surrogate_dmd
            if lambda_fm > 0.0 and guided_teacher is not None:
                fm_sub_loss = F.mse_loss(pi_pred.float(), v_star.float())
                fm_loss_acc += float(fm_sub_loss.item())
                fm_count += 1
                total_chunk_obj = total_chunk_obj + (lambda_fm / num_chunks) * fm_sub_loss

            (total_chunk_obj * backward_scale).backward()

    out = {"dmd_chunk_steps": float(sum(chosen_steps)) / num_chunks}
    if fm_count > 0:
        out["fm_anchor_loss"] = fm_loss_acc / fm_count
    return out
