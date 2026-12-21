"""Bidirectional Wan2.1 Score Network wrapper for Self-Forcing DMD (Real Score & Fake Score).

Supports both local Wan2.1-T2V-1.3B (`assets/wan_models/Wan2.1-T2V-1.3B`) and future
Wan2.1-T2V-14B directories loaded via `WanModel.from_pretrained(...)`.

Unified video latent layout: [B, F, C, H, W] (e.g. [B, 21, 16, 60, 104]).
Timestep `sigma` is in [0, 1] (0=clean, 1=noise); internally multiplied by 1000.0.
Rectified Flow conversion: x_t = (1 - sigma) * x0 + sigma * eps, v = eps - x0 => x0 = x_t - sigma * v.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from ar_flowmap.utils.sdpa_patch import (
    ensure_causal_forcing_on_path,
    patch_wan_attention_if_needed,
)

ensure_causal_forcing_on_path()
patch_wan_attention_if_needed()

from wan.modules.model import WanModel


def load_bidir_wan_model(
    model_dir: str | Path,
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = False,
) -> WanModel:
    """Load pretrained bidirectional WanModel (1.3B or 14B) from diffusers/safetensors directory."""
    model = WanModel.from_pretrained(str(model_dir))
    if gradient_checkpointing:
        model.enable_gradient_checkpointing()
    model.to(dtype=dtype)
    return model


class BidirWanScoreWrapper(nn.Module):
    """DDP-friendly bidirectional WanModel wrapper exposing flow & x0 predictions on [B, F, C, H, W]."""

    def __init__(self, model: WanModel, seq_len: int = 32760):
        super().__init__()
        self.model = model
        self.seq_len = int(seq_len)

    def predict_flow(
        self,
        noisy_video: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Predict flow velocity v = eps - x0 with shape [B, F, C, H, W].

        Args:
            noisy_video: [B, F, C, H, W]
            sigma: [B] in [0, 1]
            prompt_embeds: [B, L_text, 4096]
        """
        m = self.model
        device = m.patch_embedding.weight.device
        dtype = m.patch_embedding.weight.dtype
        b = noisy_video.shape[0]

        # WanModel._forward expects List[Tensor[C, F, H, W]], t: Tensor[B], context: List[Tensor[L, D]]
        x_bcfhw = noisy_video.permute(0, 2, 1, 3, 4).to(device=device, dtype=dtype)
        x_list = [x_bcfhw[i] for i in range(b)]

        pe = prompt_embeds.to(device=device, dtype=dtype)
        if pe.shape[0] != b:
            assert b % pe.shape[0] == 0
            pe = pe.repeat_interleave(b // pe.shape[0], dim=0)
        if pe.shape[1] > m.text_len:
            pe = pe[:, : m.text_len]
        ctx_list = [pe[i] for i in range(b)]

        t_scaled = sigma.to(device=device, dtype=torch.float32).reshape(b) * 1000.0
        # Output from WanModel._forward: Tensor[B, C, F, H, W]
        out_bcfhw = m(x_list, t=t_scaled, context=ctx_list, seq_len=self.seq_len)
        return out_bcfhw.permute(0, 2, 1, 3, 4).contiguous()

    def predict_x0(
        self,
        noisy_video: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (flow_pred, x0_pred) where x0_pred = noisy_video - sigma * flow_pred (float32)."""
        v_pred = self.predict_flow(noisy_video, sigma, prompt_embeds)
        sig_5d = sigma.to(device=noisy_video.device, dtype=torch.float32).view(-1, 1, 1, 1, 1)
        x0_pred = noisy_video.float() - sig_5d * v_pred.float()
        return v_pred, x0_pred

    def forward(
        self,
        noisy_video: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """DDP forward entrypoint returning flow_pred [B, F, C, H, W]."""
        return self.predict_flow(noisy_video, sigma, prompt_embeds)
