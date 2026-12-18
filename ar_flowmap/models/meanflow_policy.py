"""MeanFlow student wrapper for Causal Wan2.1-1.3B (arXiv:2611.31164v1 Appendix C.2 & C.5).

Parameterizes the average velocity u_theta(x_s, r, s | hist) over [r, s] (0 <= r <= s <= 1),
inducing the deterministic flow map:
    Phi^theta_{r <- s}(x_s | hist) = x_s - (s - r) * u_theta(x_s, r, s | hist).

Target time conditioning is injected via a zero-initialized MLP (`TargetTimeEmbedding`) added to
Wan2.1's `time_embedding` output BEFORE `time_projection` and `head`, so that:
  1. At initialization (step 0), u_theta(x_s, r, s | hist) == v_phi(x_s, s | hist) identically.
  2. All 30 AdaLN Transformer blocks and the output CausalHead receive (s, r) conditioning with
     only ~2.75M extra parameters (~0.2% of the 1.3B backbone).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    reset_crossattn_cache,
    reset_kv_cache,
)
from ar_flowmap.utils.sdpa_patch import warp_t
from wan.modules.model import sinusoidal_embedding_1d


class TargetTimeEmbedding(nn.Module):
    """Zero-initialized MLP embedding for MeanFlow target time r (or interval duration h = s - r)."""

    def __init__(self, freq_dim: int = 256, dim: int = 1536, cond_mode: str = "delta"):
        super().__init__()
        if cond_mode not in ("delta", "target_r"):
            raise ValueError(f"Unsupported cond_mode={cond_mode!r}; expected 'delta' or 'target_r'.")
        self.freq_dim = freq_dim
        self.dim = dim
        self.cond_mode = cond_mode
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # Zero-init ONLY the final linear projection so output is identically 0 at step 0
        # while the first linear layer immediately receives nonzero gradients on step 1.
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(
        self,
        sigma_s: torch.Tensor,
        sigma_r: torch.Tensor,
        num_frames: int,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Compute extra time embedding of shape [B * num_frames, dim]."""
        b = sigma_s.shape[0]
        s_bf = sigma_s.unsqueeze(1).expand(b, num_frames) if sigma_s.ndim == 1 else sigma_s
        r_bf = sigma_r.unsqueeze(1).expand(b, num_frames) if sigma_r.ndim == 1 else sigma_r

        if self.cond_mode == "delta":
            val = (s_bf - r_bf).clamp(min=0.0) * 1000.0
        else:
            val = r_bf.clamp(min=0.0) * 1000.0

        device = self.mlp[0].weight.device
        out_dtype = dtype if dtype is not None else self.mlp[0].weight.dtype
        sin_emb = sinusoidal_embedding_1d(self.freq_dim, val.to(device=device, dtype=torch.float32).flatten())
        return self.mlp(sin_emb.to(dtype=self.mlp[0].weight.dtype)).to(dtype=out_dtype)


class MeanFlowStudent(nn.Module):
    """Causal Wan2.1-1.3B student predicting average velocity u_theta(x_s, r, s | hist)."""

    def __init__(
        self,
        backbone_wrapper: CausalWanFlowWrapper,
        shift: float = 6.0,
        cond_mode: str = "delta",
    ):
        super().__init__()
        self.backbone = backbone_wrapper
        self.shift = float(shift)
        self.cond_mode = cond_mode
        m = backbone_wrapper.model
        self.r_time_embed = TargetTimeEmbedding(
            freq_dim=m.freq_dim,
            dim=m.dim,
            cond_mode=cond_mode,
        )

    def get_sampler_sigmas(
        self,
        num_steps: int = 4,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Descending deterministic sampler noise schedule [1.0, ..., 0.0] of length num_steps + 1."""
        u = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=dtype)
        return warp_t(u, shift=self.shift)

    def forward(
        self,
        noisy_chunk: torch.Tensor,
        sigma_s: torch.Tensor,
        sigma_r: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict[str, Any]]],
        current_start_frame: int,
    ) -> torch.Tensor:
        """Predict average velocity u_theta(x_s, r, s | hist) with shape [B, F_c, 16, 60, 104]."""
        f_c = noisy_chunk.shape[1]
        model_dtype = self.backbone.model.patch_embedding.weight.dtype
        extra_e = self.r_time_embed(sigma_s, sigma_r, num_frames=f_c, dtype=model_dtype)
        return self.backbone.forward_chunk_readonly_kv(
            noisy_chunk=noisy_chunk,
            sigma=sigma_s,
            prompt_embeds=prompt_embeds,
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start_frame=current_start_frame,
            extra_time_emb=extra_e,
        )

    @torch.no_grad()
    def jump_chunk(
        self,
        x_s: torch.Tensor,
        sigma_s: torch.Tensor,
        sigma_r: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict[str, Any]]],
        current_start_frame: int,
    ) -> torch.Tensor:
        """Deterministic flow-map jump Phi_{r <- s}(x_s) = x_s - (s - r) * u_theta(x_s, r, s | hist)."""
        u_pred = self.forward(
            noisy_chunk=x_s,
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            prompt_embeds=prompt_embeds,
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start_frame=current_start_frame,
        ).float()
        ds = (sigma_s.float() - sigma_r.float()).view(x_s.shape[0], 1, 1, 1, 1)
        return x_s.float() - ds * u_pred

    @torch.no_grad()
    def sample_chunk(
        self,
        noise_chunk: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict[str, Any]]],
        current_start_frame: int,
        num_steps: int = 4,
        return_sampler_states: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[Tuple[float, torch.Tensor]]]:
        """Deterministic N-NFE rollout for one chunk [B, 3, 16, 60, 104], zero re-noising & no CFG.

        If `return_sampler_states=True`, also returns the list of `num_steps` tuples
        `[(s_0, x_{s_0}), (s_1, x_{s_1}), ..., (s_{N-1}, x_{s_{N-1}})]` needed for Stage 2
        deterministic jump source-state construction (Appendix C.5).
        """
        b = noise_chunk.shape[0]
        device = noise_chunk.device
        sigmas = self.get_sampler_sigmas(num_steps=num_steps, device=device, dtype=torch.float32)

        x = noise_chunk.float()
        sampler_states: List[Tuple[float, torch.Tensor]] = []

        for k in range(num_steps):
            s_val = float(sigmas[k].item())
            r_val = float(sigmas[k + 1].item())
            if return_sampler_states:
                sampler_states.append((s_val, x.clone()))

            s_t = sigmas[k].expand(b)
            r_t = sigmas[k + 1].expand(b)
            x = self.jump_chunk(
                x_s=x,
                sigma_s=s_t,
                sigma_r=r_t,
                prompt_embeds=prompt_embeds,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=current_start_frame,
            )

        if return_sampler_states:
            return x, sampler_states
        return x

    @torch.no_grad()
    def sample_video(
        self,
        noise_video: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: List[Dict[str, Any]],
        num_steps: int = 4,
        chunk_frames: int = 3,
        context_sigma: float = 0.0,
        return_sampler_states: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[List[Tuple[float, torch.Tensor]]]]:
        """Autoregressively generate a full 7-chunk video [B, 21, 16, 60, 104] in 4 NFE/chunk."""
        reset_kv_cache(kv_cache)
        reset_crossattn_cache(crossattn_cache)

        total_frames = noise_video.shape[1]
        assert total_frames % chunk_frames == 0
        num_chunks = total_frames // chunk_frames

        out_chunks: List[torch.Tensor] = []
        all_states: List[List[Tuple[float, torch.Tensor]]] = []

        for c in range(num_chunks):
            f0 = c * chunk_frames
            n_chunk = noise_video[:, f0 : f0 + chunk_frames]
            res = self.sample_chunk(
                noise_chunk=n_chunk,
                prompt_embeds=prompt_embeds,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=f0,
                num_steps=num_steps,
                return_sampler_states=return_sampler_states,
            )
            if return_sampler_states:
                x0_chunk, states_c = res
                all_states.append(states_c)
            else:
                x0_chunk = res
            out_chunks.append(x0_chunk)

            if c < num_chunks - 1:
                self.backbone.cache_clean_chunk(
                    clean_chunk=x0_chunk,
                    prompt_embeds=prompt_embeds,
                    kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start_frame=f0,
                    context_sigma=context_sigma,
                )

        video = torch.cat(out_chunks, dim=1)
        if return_sampler_states:
            return video, all_states
        return video
