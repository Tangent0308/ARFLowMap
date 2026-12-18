"""Unified Guided Teacher implementing Eq. (1) Motion-Aware Guidance and Eq. (2) Anti-Drifting Guidance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ar_flowmap.models.causal_wan_hooks import CausalWanFlowWrapper
from ar_flowmap.models.uncertainty_head import UncertaintyHead, UncertaintyNormalizer


class GuidedARTeacher(nn.Module):
    """Evaluates the guided AR teacher velocity v* in Eq. (2):

        v* = v_phi + (w - 1) * (v_phi - v_phi^-) + (gamma - 1) * (v_phi - v_psi)

    where:
      - v_phi:   frozen conditional AR teacher (positive prompt)
      - v_phi^-: frozen negative-prompt AR teacher with optional patch-wise soft skip at block l=10:
                 z = z_no_skip + u * (z_skip - z_no_skip)   [Eq. (1)]
      - v_psi:   optional online drift model (positive prompt), active ONLY in Stage 2 and chunk i > 0.
    """

    def __init__(
        self,
        teacher: CausalWanFlowWrapper,
        uncertainty_head: Optional[UncertaintyHead] = None,
        uncertainty_normalizer: Optional[UncertaintyNormalizer] = None,
        skip_block_idx: int = 10,
        guidance_mode: str = "motion_aware",
        fixed_skip_weight: float = 0.0,
        w_scale: float = 5.0,
        gamma_scale: float = 1.0,
    ):
        super().__init__()
        assert guidance_mode in ("motion_aware", "skip_layer", "cfg", "none")
        self.teacher = teacher
        self.uncertainty_head = uncertainty_head
        self.uncertainty_normalizer = uncertainty_normalizer
        self.skip_block_idx = skip_block_idx
        self.guidance_mode = guidance_mode
        self.fixed_skip_weight = fixed_skip_weight
        self.w_scale = w_scale
        self.gamma_scale = gamma_scale

    @torch.no_grad()
    def predict_guided_chunk(
        self,
        noisy_chunk: torch.Tensor,
        sigma: torch.Tensor,
        chunk_idx: int,
        pos_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        kv_cache_pos: List[Dict[str, torch.Tensor]],
        ca_cache_pos: Optional[List[Dict[str, Any]]],
        kv_cache_neg: Optional[List[Dict[str, torch.Tensor]]] = None,
        ca_cache_neg: Optional[List[Dict[str, Any]]] = None,
        drift_model: Optional[CausalWanFlowWrapper] = None,
        kv_cache_drift: Optional[List[Dict[str, torch.Tensor]]] = None,
        ca_cache_drift: Optional[List[Dict[str, Any]]] = None,
        chunk_frames: int = 3,
        w_override: Optional[float] = None,
        gamma_override: Optional[float] = None,
        return_components: bool = False,
    ):
        """Compute Eq. (2) guided velocity v* for chunk `chunk_idx` using read-only history KV caches.

        Args:
            noisy_chunk: [B_q, F_c, 16, 60, 104] (B_q can be B or B*M!)
            sigma: [B_q] or [B_q, F_c] in [0, 1]
            chunk_idx: 0-indexed chunk index in [0..6]
        """
        w = self.w_scale if w_override is None else w_override
        gamma = self.gamma_scale if gamma_override is None else gamma_override
        start_frame = chunk_idx * chunk_frames
        b_q, f_c = noisy_chunk.shape[:2]

        need_feat = (
            self.guidance_mode == "motion_aware"
            and w != 1.0
            and self.uncertainty_head is not None
            and self.uncertainty_normalizer is not None
        )

        # 1. Positive branch v_phi (and optionally detached block-l feature for uncertainty head)
        if need_feat:
            v_pos, block_feat = self.teacher.forward_chunk_readonly_kv(
                noisy_chunk=noisy_chunk,
                sigma=sigma,
                prompt_embeds=pos_embeds,
                kv_cache=kv_cache_pos,
                crossattn_cache=ca_cache_pos,
                current_start_frame=start_frame,
                return_block_idx=self.skip_block_idx,
            )
        else:
            v_pos = self.teacher.forward_chunk_readonly_kv(
                noisy_chunk=noisy_chunk,
                sigma=sigma,
                prompt_embeds=pos_embeds,
                kv_cache=kv_cache_pos,
                crossattn_cache=ca_cache_pos,
                current_start_frame=start_frame,
            )
            block_feat = None

        v_star = v_pos.float()
        v_neg = None
        skip_u = None

        # 2. Negative CFG / Motion-Aware branch v_phi^-
        if self.guidance_mode != "none" and w != 1.0:
            assert kv_cache_neg is not None, "kv_cache_neg required when w != 1.0"
            soft_skip_idx: Optional[int] = None
            if self.guidance_mode == "motion_aware":
                assert block_feat is not None
                u_hat = self.uncertainty_head(block_feat, num_frames=f_c, sigma=sigma)  # [B_q, F_c, N_p]
                c_idx_t = torch.tensor(chunk_idx, device=noisy_chunk.device, dtype=torch.long)
                skip_u = self.uncertainty_normalizer.compute_skip_weights(u_hat, c_idx_t, sigma)  # [B_q, F_c*N_p, 1]
                soft_skip_idx = self.skip_block_idx
            elif self.guidance_mode == "skip_layer" and self.fixed_skip_weight > 0.0:
                n_tok = f_c * self.teacher.frame_seq_len
                skip_u = torch.full(
                    (b_q, n_tok, 1), self.fixed_skip_weight, device=noisy_chunk.device, dtype=torch.float32
                )
                soft_skip_idx = self.skip_block_idx

            v_neg = self.teacher.forward_chunk_readonly_kv(
                noisy_chunk=noisy_chunk,
                sigma=sigma,
                prompt_embeds=neg_embeds,
                kv_cache=kv_cache_neg,
                crossattn_cache=ca_cache_neg,
                current_start_frame=start_frame,
                soft_skip_block_idx=soft_skip_idx,
                soft_skip_weight=skip_u,
            )
            v_star = v_star + (w - 1.0) * (v_pos.float() - v_neg.float())

        # 3. Anti-Drifting Guidance branch v_psi (active ONLY for chunk_idx > 0 and gamma != 1.0)
        v_drift = None
        if drift_model is not None and gamma != 1.0 and chunk_idx > 0:
            assert kv_cache_drift is not None, "kv_cache_drift required when drift_model is active"
            v_drift = drift_model.forward_chunk_readonly_kv(
                noisy_chunk=noisy_chunk,
                sigma=sigma,
                prompt_embeds=pos_embeds,
                kv_cache=kv_cache_drift,
                crossattn_cache=ca_cache_drift,
                current_start_frame=start_frame,
            )
            v_star = v_star + (gamma - 1.0) * (v_pos.float() - v_drift.float())

        if return_components:
            return {
                "v_star": v_star,
                "v_pos": v_pos.float(),
                "v_neg": v_neg.float() if v_neg is not None else None,
                "v_drift": v_drift.float() if v_drift is not None else None,
                "skip_u": skip_u,
            }
        return v_star
