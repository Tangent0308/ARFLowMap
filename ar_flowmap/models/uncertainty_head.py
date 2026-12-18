"""Uncertainty Head and 64-bin per-chunk Normalizer for Motion-Aware Guidance (Section 4.3 & Appendix C.3)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ar_flowmap.utils.sdpa_patch import ensure_causal_forcing_on_path

ensure_causal_forcing_on_path()
from wan.modules.model import WanLayerNorm, WanRMSNorm, sinusoidal_embedding_1d


class UncertaintyHead(nn.Module):
    """Single frame-local Transformer layer on detached features of Teacher block l=10.

    Predicts a scalar log-uncertainty u_hat_p for each spatial patch (2x2 latent pixels of one frame).
    For Wan2.1-1.3B (480x832), each latent frame has Hp x Wp = 30 x 52 = 1560 patches and D = 1536.
    """

    def __init__(
        self,
        dim: int = 1536,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        freq_dim: int = 256,
        qk_norm: bool = True,
        use_time_cond: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.freq_dim = freq_dim
        self.use_time_cond = use_time_cond

        ffn_dim = int(dim * ffn_ratio)

        self.norm1 = WanLayerNorm(dim, eps=eps, elementwise_affine=not use_time_cond)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        self.norm2 = WanLayerNorm(dim, eps=eps, elementwise_affine=not use_time_cond)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

        if use_time_cond:
            self.time_mlp = nn.Sequential(
                nn.Linear(freq_dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim * 6),
            )
            self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

        self.out_norm = nn.LayerNorm(dim, eps=eps)
        self.out_proj = nn.Linear(dim, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        block_feat: torch.Tensor,
        num_frames: int,
        sigma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict per-patch log-uncertainty u_hat of shape [B, F, N_p] in float32."""
        b, total_tokens, d = block_feat.shape
        assert total_tokens % num_frames == 0, f"tokens {total_tokens} not divisible by F={num_frames}"
        n_p = total_tokens // num_frames

        x = block_feat.detach().to(dtype=self.q.weight.dtype).reshape(b * num_frames, n_p, d)

        if self.use_time_cond and sigma is not None:
            sigma_bf = sigma.unsqueeze(1).expand(b, num_frames) if sigma.ndim == 1 else sigma
            t_scaled = sigma_bf.reshape(b * num_frames).to(device=x.device, dtype=torch.float32) * 1000.0
            t_emb = sinusoidal_embedding_1d(self.freq_dim, t_scaled).to(dtype=x.dtype)
            mods = (self.modulation + self.time_mlp(t_emb).view(b * num_frames, 6, d)).chunk(6, dim=1)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
            h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        else:
            gate_msa = gate_mlp = None
            h = self.norm1(x)

        q = self.norm_q(self.q(h)).view(b * num_frames, n_p, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.norm_k(self.k(h)).view(b * num_frames, n_p, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(b * num_frames, n_p, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = self.o(attn_out.transpose(1, 2).contiguous().view(b * num_frames, n_p, d))

        if gate_msa is not None:
            x = x + attn_out * gate_msa
            h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
            x = x + self.ffn(h2) * gate_mlp
        else:
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))

        u_hat = self.out_proj(self.out_norm(x)).squeeze(-1).float()
        return u_hat.view(b, num_frames, n_p)


def compute_patch_mse_residual(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    patch_h: int = 2,
    patch_w: int = 2,
) -> torch.Tensor:
    """Compute patch-wise mean squared flow-matching residual e_p [B, F, Hp*Wp]."""
    b, f, c, h, w = v_pred.shape
    hp, wp = h // patch_h, w // patch_w
    diff_sq = (v_pred.float() - v_target.float()).pow(2)
    diff_sq = diff_sq.view(b, f, c, hp, patch_h, wp, patch_w)
    return diff_sq.mean(dim=(2, 4, 6)).reshape(b, f, hp * wp)


def uncertainty_nll_loss(
    u_hat: torch.Tensor,
    e_p: torch.Tensor,
    clamp_min: float = -12.0,
    clamp_max: float = 12.0,
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL loss: 0.5 * (e_p * exp(-u_hat) + u_hat)."""
    u_safe = u_hat.float().clamp(min=clamp_min, max=clamp_max)
    return (0.5 * (e_p.float() * torch.exp(-u_safe) + u_safe)).mean()


def smooth_uncertainty_3x3(u_hat: torch.Tensor, hp: int = 30, wp: int = 52) -> torch.Tensor:
    """Apply 3x3 spatial mean pooling per latent frame to obtain u_tilde [B, F, Hp*Wp].

    Uses count_include_pad=False so negative log-uncertainties do not get pulled toward 0 at frame borders.
    """
    b, f, n_p = u_hat.shape
    assert n_p == hp * wp, f"Expected {hp * wp} patches, got {n_p}"
    grid = u_hat.float().view(b * f, 1, hp, wp)
    return F.avg_pool2d(grid, kernel_size=3, stride=1, padding=1, count_include_pad=False).view(b, f, n_p)


class UncertaintyNormalizer(nn.Module):
    """Per-chunk, 64-noise-level linear-interpolation normalizer (Appendix C.3).

    Computes u_p = max(0, u_bar + sigma_u * (u_tilde_p - mu) / std) with u_bar = sigma_u = 0.5.
    """

    def __init__(
        self,
        num_chunks: int = 7,
        num_noise_levels: int = 64,
        u_bar: float = 0.5,
        sigma_u: float = 0.5,
        hp: int = 30,
        wp: int = 52,
    ):
        super().__init__()
        self.num_chunks = num_chunks
        self.num_noise_levels = num_noise_levels
        self.u_bar = u_bar
        self.sigma_u = sigma_u
        self.hp = hp
        self.wp = wp

        self.register_buffer("noise_grid", torch.linspace(0.0, 1.0, num_noise_levels))
        self.register_buffer("mu", torch.zeros(num_chunks, num_noise_levels))
        self.register_buffer("std", torch.ones(num_chunks, num_noise_levels))

    def load_stats(self, stats_dict: dict) -> None:
        self.noise_grid.copy_(stats_dict["noise_grid"].float())
        self.mu.copy_(stats_dict["mu"].float())
        self.std.copy_(stats_dict["std"].float())

    def get_stats_dict(self) -> dict:
        return {
            "noise_grid": self.noise_grid.cpu(),
            "mu": self.mu.cpu(),
            "std": self.std.cpu(),
            "u_bar": self.u_bar,
            "sigma_u": self.sigma_u,
            "hp": self.hp,
            "wp": self.wp,
        }

    def interpolate_mu_std(
        self,
        chunk_indices: torch.Tensor,
        sigma: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Linearly interpolate (mu, std) along the 64-level noise grid for each (chunk_idx, sigma)."""
        grid = self.noise_grid.to(device=sigma.device, dtype=torch.float32)
        mu_tbl = self.mu.to(device=sigma.device, dtype=torch.float32)
        std_tbl = self.std.to(device=sigma.device, dtype=torch.float32)

        sig = sigma.float().clamp(min=grid[0].item(), max=grid[-1].item())
        c_idx = chunk_indices.to(device=sigma.device, dtype=torch.long).clamp(0, self.num_chunks - 1)
        c_idx, sig = torch.broadcast_tensors(c_idx, sig)

        hi = torch.searchsorted(grid, sig.contiguous(), right=False).clamp(1, self.num_noise_levels - 1)
        lo = hi - 1

        g_lo = grid[lo]
        g_hi = grid[hi]
        alpha = (sig - g_lo) / (g_hi - g_lo + 1e-8)

        mu_val = mu_tbl[c_idx, lo] + alpha * (mu_tbl[c_idx, hi] - mu_tbl[c_idx, lo])
        std_val = std_tbl[c_idx, lo] + alpha * (std_tbl[c_idx, hi] - std_tbl[c_idx, lo])
        return mu_val, std_val

    def compute_skip_weights(
        self,
        u_hat: torch.Tensor,
        chunk_indices: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Convert raw log-uncertainty u_hat [B, F, N_p] into soft-skip weights u_p [B, F * N_p, 1]."""
        b, f, n_p = u_hat.shape
        u_tilde = smooth_uncertainty_3x3(u_hat, hp=self.hp, wp=self.wp)

        sigma_bf = sigma.unsqueeze(1).expand(b, f) if sigma.ndim == 1 else sigma
        if chunk_indices.ndim == 0:
            c_bf = chunk_indices.view(1, 1).expand(b, f)
        elif chunk_indices.ndim == 1:
            c_bf = chunk_indices.view(1, f).expand(b, f)
        else:
            c_bf = chunk_indices

        mu_bf, std_bf = self.interpolate_mu_std(c_bf, sigma_bf)
        z = (u_tilde - mu_bf.unsqueeze(-1)) / (std_bf.unsqueeze(-1) + 1e-6)
        u_p = torch.clamp(self.u_bar + self.sigma_u * z, min=0.0)
        return u_p.reshape(b, f * n_p, 1)
