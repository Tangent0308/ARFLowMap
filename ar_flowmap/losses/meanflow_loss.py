"""Finite-Difference MeanFlow ESD loss with adaptive weighting (arXiv:2611.31164v1 Appendix C.2 & C.5).

MeanFlow predicts the average velocity u_theta(x_s, r, s | hist) over [r, s] (0 <= r <= s <= 1),
inducing Phi^theta_{r <- s}(x_s | hist) = x_s - (s - r) * u_theta(x_s, r, s | hist).

Training target (Appendix C.2):
    u_target = v*(x_s, s | hist) - (s - r) * sg[ (u_theta(x_s, r, s) - u_theta(x_tilde_t, r, t)) / (s - t) ]
where x_tilde_t = x_s - (s - t) * v*(x_s, s | hist) is one guided teacher Euler step backward in noise
time from s to t (r <= t < s), avoiding Jacobian-vector products (JVP) altogether.

Adaptive loss weighting (Geng et al., MeanFlow):
    w = 1 / (sg[err_sq] + c)^p,    L = mean(w * err_sq).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch

from ar_flowmap.utils.sdpa_patch import warp_t


def sample_meanflow_times(
    batch_size: int,
    shift: float = 6.0,
    ratio_r_eq_s: float = 0.25,
    fd_step_u: float = 1.0 / 32.0,
    time_sampler: str = "uniform",
    logit_mean: float = -0.4,
    logit_std: float = 1.0,
    min_u: float = 0.01,
    max_u: float = 1.0,
    device: torch.device | str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (sigma_s, sigma_r, sigma_t, is_diag) with 0 <= sigma_r <= sigma_t <= sigma_s <= 1.

    Sampling happens in unwarped progress space u in [min_u, max_u] and maps through warp_t(u, shift=6):
      - Draw u1, u2; set u_s = max(u1, u2), u_r = min(u1, u2).
      - With probability `ratio_r_eq_s`, set u_r = u_s (diagonal flow matching r == s).
      - For off-diagonal samples, set finite-difference target u_t = max(u_r, u_s - fd_step_u),
        matching one 32-step teacher Euler step when fd_step_u = 1/32.
      - Any off-diagonal pair with u_s - u_r < 1e-3 is snapped to diagonal to avoid division noise.
    """
    if time_sampler == "uniform":
        u1 = torch.empty((batch_size,), device=device, dtype=torch.float32).uniform_(min_u, max_u)
        u2 = torch.empty((batch_size,), device=device, dtype=torch.float32).uniform_(min_u, max_u)
    elif time_sampler == "logit_normal":
        z1 = torch.randn((batch_size,), device=device, dtype=torch.float32) * logit_std + logit_mean
        z2 = torch.randn((batch_size,), device=device, dtype=torch.float32) * logit_std + logit_mean
        u1 = torch.sigmoid(z1).clamp(min=min_u, max=max_u)
        u2 = torch.sigmoid(z2).clamp(min=min_u, max=max_u)
    else:
        raise ValueError(f"Unsupported time_sampler={time_sampler!r}")

    u_s = torch.maximum(u1, u2)
    u_r = torch.minimum(u1, u2)

    if ratio_r_eq_s > 0.0:
        diag_mask = torch.rand((batch_size,), device=device) < ratio_r_eq_s
        u_r = torch.where(diag_mask, u_s, u_r)

    # Guard tiny intervals where (s - t) would amplify BF16 quantization error
    tiny_gap = (u_s - u_r) < 1e-3
    u_r = torch.where(tiny_gap, u_s, u_r)
    is_diag = (u_s - u_r) < 1e-6

    u_t = torch.where(is_diag, u_s, torch.maximum(u_r, u_s - fd_step_u))

    sigma_s = warp_t(u_s, shift=shift)
    sigma_r = warp_t(u_r, shift=shift)
    sigma_t = warp_t(u_t, shift=shift)
    return sigma_s, sigma_r, sigma_t, is_diag


def compute_fd_meanflow_target(
    v_star: torch.Tensor,
    u_cur: torch.Tensor,
    u_next: Optional[torch.Tensor],
    sigma_s: torch.Tensor,
    sigma_r: torch.Tensor,
    sigma_t: torch.Tensor,
    is_diag: torch.Tensor,
    min_dt: float = 1e-5,
) -> torch.Tensor:
    """Pure math helper computing detached MeanFlow finite-difference target u_target.

        u_target = v* - (s - r) * sg[ (u_cur - u_next) / (s - t) ]    for r < s
                 = v*                                                  for r == s
    """
    b = v_star.shape[0]
    shape = (b,) + (1,) * (v_star.ndim - 1)
    v_f = v_star.detach().float()
    if u_next is None or bool(is_diag.all().item()):
        return v_f

    sr = (sigma_s.float() - sigma_r.float()).view(shape)
    st = (sigma_s.float() - sigma_t.float()).clamp(min=min_dt).view(shape)
    du_ds = (u_cur.detach().float() - u_next.detach().float()) / st
    off_diag_target = v_f - sr * du_ds
    diag_view = is_diag.view(shape)
    return torch.where(diag_view, v_f, off_diag_target).detach()


def adaptive_meanflow_loss(
    u_pred: torch.Tensor,
    u_target: torch.Tensor,
    adaptive_p: float = 1.0,
    adaptive_c: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute MeanFlow adaptive-weighted loss and unweighted raw MSE (both scalar tensors)."""
    err_sq = (u_pred.float() - u_target.detach().float()).pow(2)
    per_sample_mse = err_sq.flatten(1).mean(dim=1)  # [B]
    raw_mse = per_sample_mse.mean()
    if adaptive_p > 0.0:
        weight = 1.0 / (per_sample_mse.detach() + adaptive_c).pow(adaptive_p)
        ada_loss = (weight * per_sample_mse).mean()
    else:
        ada_loss = raw_mse
    return ada_loss, raw_mse


@torch.no_grad()
def build_sf_meanflow_source_states(
    student_mod,
    sampler_states: List[Tuple[float, torch.Tensor]],
    sigma_s: torch.Tensor,
    prompt_embeds: torch.Tensor,
    student_kv: List[Dict[str, torch.Tensor]],
    student_ca: Optional[List[Dict[str, Any]]],
    start_frame: int,
) -> torch.Tensor:
    """Build Stage 2 on-policy MeanFlow source states via deterministic jump from sampler grid (Appendix C.5).

    Let s_k be the last sampler node with s_k >= s (sampler_states is descending: s_0=1.0 > s_1 > ... > s_{N-1}).
    Returns x^i_s = Phi^theta_{s <- s_k}(x^i_{s_k} | hist_hat) without re-noising.
    """
    b = sigma_s.shape[0]
    device = sigma_s.device
    out_list: List[torch.Tensor] = []

    for bi in range(b):
        s_target = float(sigma_s[bi].item())
        # Find the last (smallest) sampler time s_k >= s_target
        chosen_s, chosen_x = sampler_states[0]
        for s_k, x_k in sampler_states:
            if s_k >= s_target - 1e-6:
                chosen_s, chosen_x = s_k, x_k

        x_k_i = chosen_x[bi : bi + 1] if chosen_x.shape[0] > 1 else chosen_x
        if chosen_s - s_target <= 1e-5:
            out_list.append(x_k_i.float().clone())
        else:
            pe_i = prompt_embeds[bi : bi + 1] if prompt_embeds.shape[0] > 1 else prompt_embeds
            s_k_t = torch.tensor([chosen_s], device=device, dtype=torch.float32)
            s_tgt_t = torch.tensor([s_target], device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_s_i = student_mod.jump_chunk(
                    x_s=x_k_i,
                    sigma_s=s_k_t,
                    sigma_r=s_tgt_t,
                    prompt_embeds=pe_i,
                    kv_cache=student_kv,
                    crossattn_cache=student_ca,
                    current_start_frame=start_frame,
                )
            out_list.append(x_s_i.float())

    return torch.cat(out_list, dim=0)


def compute_meanflow_chunk_loss(
    student,
    guided_teacher,
    chunk_idx: int,
    x_s: torch.Tensor,
    sigma_s: torch.Tensor,
    sigma_r: torch.Tensor,
    sigma_t: torch.Tensor,
    is_diag: torch.Tensor,
    pos_embeds: torch.Tensor,
    neg_embeds: torch.Tensor,
    student_kv: List[Dict[str, torch.Tensor]],
    student_ca: Optional[List[Dict[str, Any]]],
    teacher_kv_pos: List[Dict[str, torch.Tensor]],
    teacher_ca_pos: List[Dict[str, Any]],
    teacher_kv_neg: Optional[List[Dict[str, torch.Tensor]]],
    teacher_ca_neg: Optional[List[Dict[str, Any]]],
    drift_model=None,
    drift_kv: Optional[List[Dict[str, torch.Tensor]]] = None,
    drift_ca: Optional[List[Dict[str, Any]]] = None,
    chunk_frames: int = 3,
    adaptive_p: float = 1.0,
    adaptive_c: float = 1e-3,
    backward_scale: Optional[float] = None,
    sync_on_last: bool = False,
) -> Dict[str, float]:
    """Compute (and optionally backprop) Finite-Difference MeanFlow ESD loss for one chunk.

    Supports both single query (B=1) and multi-query micro-batches (B_q = B * Q) via read-only KV broadcast.
    Backward is executed strictly OUTSIDE torch.amp.autocast to remain compatible with
    `use_reentrant=False` gradient checkpointing.
    """
    b = x_s.shape[0]
    start_frame = chunk_idx * chunk_frames
    student_mod = student.module if hasattr(student, "module") else student
    has_no_sync = hasattr(student, "no_sync")

    # 1. Guided AR Teacher velocity v*(x_s, s | hist) and one teacher Euler step x_tilde_t (no grad)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        teacher_out = guided_teacher.predict_guided_chunk(
            noisy_chunk=x_s,
            sigma=sigma_s,
            chunk_idx=chunk_idx,
            pos_embeds=pos_embeds,
            neg_embeds=neg_embeds,
            kv_cache_pos=teacher_kv_pos,
            ca_cache_pos=teacher_ca_pos,
            kv_cache_neg=teacher_kv_neg,
            ca_cache_neg=teacher_ca_neg,
            drift_model=drift_model,
            kv_cache_drift=drift_kv,
            ca_cache_drift=drift_ca,
            chunk_frames=chunk_frames,
            return_components=True,
        )
        v_star = teacher_out["v_star"].detach()
        skip_u = teacher_out["skip_u"]

        dt_fd = (sigma_s.float() - sigma_t.float()).view(b, 1, 1, 1, 1)
        x_tilde_t = (x_s.float() - dt_fd * v_star.float()).detach()

    # 2. Student forward (with grad) + detached FD forward u_theta(x_tilde_t, r, t) for off-diagonal queries
    sync_ctx = nullcontext() if (not has_no_sync or sync_on_last) else student.no_sync()
    with sync_ctx:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_pred = student(
                noisy_chunk=x_s,
                sigma_s=sigma_s,
                sigma_r=sigma_r,
                prompt_embeds=pos_embeds,
                kv_cache=student_kv,
                crossattn_cache=student_ca,
                current_start_frame=start_frame,
            )

            u_next = None
            if not bool(is_diag.all().item()):
                with torch.no_grad():
                    u_next = student_mod(
                        noisy_chunk=x_tilde_t,
                        sigma_s=sigma_t,
                        sigma_r=sigma_r,
                        prompt_embeds=pos_embeds,
                        kv_cache=student_kv,
                        crossattn_cache=None,
                        current_start_frame=start_frame,
                    ).detach()

        # 3. Target construction, adaptive loss, and backward strictly OUTSIDE autocast!
        u_target = compute_fd_meanflow_target(
            v_star=v_star,
            u_cur=u_pred,
            u_next=u_next,
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            sigma_t=sigma_t,
            is_diag=is_diag,
        )
        ada_loss, raw_mse = adaptive_meanflow_loss(
            u_pred=u_pred,
            u_target=u_target,
            adaptive_p=adaptive_p,
            adaptive_c=adaptive_c,
        )

        if backward_scale is not None:
            (ada_loss * backward_scale).backward()

    metrics: Dict[str, float] = {
        "loss": float(ada_loss.item()),
        "raw_mse": float(raw_mse.item()),
        "diag_frac": float(is_diag.float().mean().item()),
    }
    if skip_u is not None:
        metrics["mean_skip_u"] = float(skip_u.float().mean().item())
    return metrics
