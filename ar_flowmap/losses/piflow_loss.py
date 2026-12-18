"""pi-Flow Lagrangian Self-Distillation (Eq. 4) and Drift Model Flow-Matching (Appendix C.4) losses."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ar_flowmap.utils.sdpa_patch import warp_t


def sample_source_and_target_indices(
    batch_size: int,
    source_grid_indices: List[int],
    max_jump_intervals: int = 64,
    device: torch.device | str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-sample (start_idx b, target_interval j) pairs for M source states.

    For each b in source_grid_indices (e.g. [128, 112, 96, 80, 64, 48, 32, 16], M=8):
      j ~ Uniform{ max(0, b - max_jump_intervals), ..., b - 1 }
    so 1 <= b - j <= max_jump_intervals (0.5 in unwarped grid space for K=128, L_max=64).

    Returns:
        b_all: LongTensor [B * M]
        j_all: LongTensor [B * M]
    """
    b_list = []
    j_list = []
    for b_val in source_grid_indices:
        lo = max(0, b_val - max_jump_intervals)
        hi = b_val  # exclusive -> max value is b_val - 1
        j_rand = torch.randint(low=lo, high=hi, size=(batch_size,), device=device, dtype=torch.long)
        b_list.append(torch.full((batch_size,), b_val, device=device, dtype=torch.long))
        j_list.append(j_rand)
    # Interleave so sample order is [b0_m0, b0_m1, ..., b0_m(M-1), b1_m0, ...]
    # matching repeat_interleave(M, dim=0) used in read-only KV cache broadcasting!
    b_bm = torch.stack(b_list, dim=1).reshape(-1)  # [B*M]
    j_bm = torch.stack(j_list, dim=1).reshape(-1)  # [B*M]
    return b_bm, j_bm


def compute_piflow_chunk_loss(
    student,
    guided_teacher,
    chunk_idx: int,
    source_states: List[Tuple[int, torch.Tensor]],
    pos_embeds: torch.Tensor,
    neg_embeds: torch.Tensor,
    student_kv: List[Dict[str, torch.Tensor]],
    student_ca: List[Dict[str, Any]],
    teacher_kv_pos: List[Dict[str, torch.Tensor]],
    teacher_ca_pos: List[Dict[str, Any]],
    teacher_kv_neg: Optional[List[Dict[str, torch.Tensor]]],
    teacher_ca_neg: Optional[List[Dict[str, Any]]],
    drift_model=None,
    drift_kv: Optional[List[Dict[str, torch.Tensor]]] = None,
    drift_ca: Optional[List[Dict[str, Any]]] = None,
    max_jump_intervals: int = 64,
    chunk_frames: int = 3,
    target_eval_point: str = "midpoint",
    state_micro_batch: int = 4,
    backward_scale: Optional[float] = None,
    sync_on_last: bool = False,
) -> Dict[str, float]:
    """Compute (and optionally backprop) Eq. (4) LSD loss for one chunk across M source states.

    Args:
        source_states: List of M tuples `(grid_b, x_b)` where `x_b` has shape [B, F_c, 16, 60, 104].
        target_eval_point:
          - "midpoint": integrate to t_mid = 0.5*(tau_j + tau_{j+1}) (end_fraction=0.5, strictly > 0)
          - "upper":    integrate to t_hi = tau_{j+1} (end_fraction=0.0, strictly > 0, pure PDD Euler)
        state_micro_batch: Split the M source states into sub-batches of this size to bound VRAM.
        backward_scale: If not None, calls `(loss * backward_scale).backward()` per sub-batch so
          peak activation memory stays constant regardless of M or num_chunks!
    """
    assert target_eval_point in ("midpoint", "upper")
    end_fraction = 0.5 if target_eval_point == "midpoint" else 0.0

    m_total = len(source_states)
    b = source_states[0][1].shape[0]
    device = source_states[0][1].device
    student_mod = student.module if hasattr(student, "module") else student
    taus = student_mod.taus.to(device=device, dtype=torch.float32)

    start_frame = chunk_idx * chunk_frames
    total_loss_val = 0.0
    total_skip_u = 0.0
    skip_u_count = 0

    # Process source states in micro-batches of size `state_micro_batch` (e.g. 4 out of M=8)
    has_no_sync = hasattr(student, "no_sync")
    for m0 in range(0, m_total, state_micro_batch):
        sub_states = source_states[m0 : m0 + state_micro_batch]
        m_sub = len(sub_states)
        is_last_sub = (m0 + state_micro_batch) >= m_total
        sub_b_vals = [st[0] for st in sub_states]

        # Stack into [B, m_sub, F_c, C, H, W] -> [B * m_sub, F_c, C, H, W]
        # Order matches repeat_interleave(m_sub, dim=0) in read-only KV broadcast!
        x_s_sub = torch.stack([st[1] for st in sub_states], dim=1).reshape(b * m_sub, *sub_states[0][1].shape[1:])
        b_idx, j_idx = sample_source_and_target_indices(
            batch_size=b,
            source_grid_indices=sub_b_vals,
            max_jump_intervals=max_jump_intervals,
            device=device,
        )
        sigma_s = taus[b_idx]  # [B * m_sub]

        sync_ctx = nullcontext() if (not has_no_sync or (sync_on_last and is_last_sub)) else student.no_sync()
        with sync_ctx:
            # Keep autocast strictly around forward passes, NEVER around .backward() (required for checkpointing!)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1. Student forward pass (with gradients) at source state (x_s, s)
                pi_pred, x_tok, e_head, grid_sizes = student(
                    noisy_chunk=x_s_sub,
                    sigma=sigma_s,
                    prompt_embeds=pos_embeds,
                    kv_cache=student_kv,
                    crossattn_cache=student_ca,
                    current_start_frame=start_frame,
                    interval_idx=j_idx,
                )

                # 2. Detached closed-form rollout from s=tau_b -> target time t inside interval j
                with torch.no_grad():
                    dx = student_mod.policy_head.integrate_delta_x(
                        x_tok.detach(),
                        e_head.detach(),
                        grid_sizes,
                        start_idx=b_idx,
                        end_idx=j_idx,
                        end_fraction=end_fraction,
                    )
                    x_t_hat = (x_s_sub.float() - dx).detach()
                    if target_eval_point == "midpoint":
                        sigma_t = 0.5 * (taus[j_idx] + taus[j_idx + 1])
                    else:
                        sigma_t = taus[j_idx + 1]

                    # 3. Guided AR Teacher target velocity v*(sg[x_hat_t], t | hist) [Eq. (2)]
                    teacher_out = guided_teacher.predict_guided_chunk(
                        noisy_chunk=x_t_hat,
                        sigma=sigma_t,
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
                    if teacher_out["skip_u"] is not None:
                        total_skip_u += teacher_out["skip_u"].float().mean().item() * m_sub
                        skip_u_count += m_sub

            # 4. Student policy velocity MSE loss [Eq. (4)] & backward strictly OUTSIDE autocast!
            sub_loss = F.mse_loss(pi_pred.float(), v_star.float())
            weight = m_sub / float(m_total)
            total_loss_val += sub_loss.item() * weight

            if backward_scale is not None:
                (sub_loss * (backward_scale * weight)).backward()

    metrics = {"loss": total_loss_val}
    if skip_u_count > 0:
        metrics["mean_skip_u"] = total_skip_u / skip_u_count
    return metrics


def compute_drift_model_loss(
    drift_model,
    rollout_latents: torch.Tensor,
    pos_embeds: torch.Tensor,
    drift_kv: Optional[List[Dict[str, torch.Tensor]]] = None,
    drift_ca: Optional[List[Dict[str, Any]]] = None,
    shift: float = 6.0,
    chunk_frames: int = 3,
    min_u: float = 0.01,
    max_u: float = 0.99,
    backward_scale: Optional[float] = None,
    sync_on_last: bool = False,
) -> float | torch.Tensor:
    """Online flow-matching loss L_psi for Drift Model v_psi on student rollout chunks i > 1 (Appendix C.4).

        L_psi = E || v_psi((1-t)*x_hat_0^i + t*x_1^i, t | x_hat_0^{<i}) - (x_1^i - x_hat_0^i) ||^2,  i > 1.

    Uses chunkwise read-only KV cache (Hopper cuDNN FA3) over chunks 1..6 with chunk-by-chunk
    backprop so peak VRAM stays tiny (~3GB activations) and speed is 2.5x faster than 65K FlexAttention.
    """
    x_hat = rollout_latents.detach().float()
    b, f, c, h, w = x_hat.shape
    num_chunks = f // chunk_frames
    device = x_hat.device
    drift_raw = drift_model.module if hasattr(drift_model, "module") else drift_model
    has_no_sync = hasattr(drift_model, "no_sync")

    assert drift_kv is not None and drift_ca is not None, "drift_kv and drift_ca required for chunkwise drift loss"

    # Populate clean rollout history KV cache once for chunks 0..5 (no grad)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        drift_raw.cache_clean_video_prefix(
            x_hat, pos_embeds, drift_kv, drift_ca, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
        )

    # Supervise chunks c = 1 .. num_chunks - 1 (i > 1, 6 chunks total)
    n_sup = num_chunks - 1
    total_loss_val = 0.0
    losses = []

    for c_idx in range(1, num_chunks):
        f0 = c_idx * chunk_frames
        x0_c = x_hat[:, f0 : f0 + chunk_frames]
        u_c = torch.empty((b,), device=device, dtype=torch.float32).uniform_(min_u, max_u)
        sig_c = warp_t(u_c, shift=shift)
        eps_c = torch.randn_like(x0_c)
        sig_5d = sig_c.view(b, 1, 1, 1, 1)
        noisy_c = (1.0 - sig_5d) * x0_c + sig_5d * eps_c
        target_c = eps_c - x0_c

        is_last_chunk = (c_idx == num_chunks - 1)
        sync_ctx = nullcontext() if (not has_no_sync or (sync_on_last and is_last_chunk)) else drift_model.no_sync()
        with sync_ctx:
            # Autocast strictly around forward ONLY, never around .backward()!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = drift_model(
                    mode="chunk_readonly_kv",
                    noisy_chunk=noisy_c,
                    sigma=sig_c,
                    prompt_embeds=pos_embeds,
                    kv_cache=drift_kv,
                    crossattn_cache=None,
                    current_start_frame=f0,
                )
            c_loss = F.mse_loss(v_pred.float(), target_c.float())
            total_loss_val += c_loss.item() / n_sup
            if backward_scale is not None:
                (c_loss * (backward_scale / n_sup)).backward()
            else:
                losses.append(c_loss)

    if backward_scale is not None:
        return total_loss_val
    return sum(losses) / n_sup
