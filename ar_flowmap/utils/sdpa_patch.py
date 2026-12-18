"""Path setup, SDPA fallback patch for Wan2.1 flash_attention, and FlowMap time-grid utilities."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAUSAL_FORCING_ROOT = PROJECT_ROOT / "third_party" / "Causal-Forcing"

# Standard Wan2.1-T2V-1.3B negative prompt from Causal-Forcing / Self-Forcing configs
WAN_DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


def ensure_causal_forcing_on_path() -> None:
    """Add third_party/Causal-Forcing to sys.path if not already present."""
    cf_str = str(CAUSAL_FORCING_ROOT)
    if cf_str not in sys.path:
        sys.path.insert(0, cf_str)


def sdpa_flash_attention_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens: Optional[torch.Tensor] = None,
    k_lens: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    q_scale: Optional[float] = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    deterministic: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    version: Optional[int] = None,
) -> torch.Tensor:
    """Drop-in PyTorch SDPA replacement for wan.modules.attention.flash_attention.

    Input shapes:
        q: [B, Lq, Nq, D]
        k: [B, Lk, Nk, D]
        v: [B, Lk, Nk, Dv]
    Returns:
        out: [B, Lq, Nq, Dv] in original q.dtype
    """
    out_dtype = q.dtype
    half_dtypes = (torch.float16, torch.bfloat16)
    compute_dtype = q.dtype if q.dtype in half_dtypes else dtype

    q_t = q.to(compute_dtype)
    k_t = k.to(compute_dtype)
    v_t = v.to(compute_dtype)
    if q_scale is not None:
        q_t = q_t * q_scale

    # Transpose to [B, H, L, D] for PyTorch SDPA
    q_t = q_t.transpose(1, 2)
    k_t = k_t.transpose(1, 2)
    v_t = v_t.transpose(1, 2)

    attn_mask = None
    if k_lens is not None:
        b, _, lk, _ = k_t.shape
        if not (k_lens == lk).all():
            arange_k = torch.arange(lk, device=k_t.device).unsqueeze(0)
            attn_mask = (arange_k < k_lens.to(k_t.device).unsqueeze(1))[:, None, None, :]

    if attn_mask is None and q_t.is_cuda and q_t.dtype in (torch.bfloat16, torch.float16):
        # Force Hopper cuDNN FlashAttention-3 (2.0x faster fwd & bwd on H100 than FA2!)
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                out = F.scaled_dot_product_attention(
                    q_t,
                    k_t,
                    v_t,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=causal,
                    scale=softmax_scale,
                )
        except RuntimeError:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                out = F.scaled_dot_product_attention(
                    q_t,
                    k_t,
                    v_t,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=causal,
                    scale=softmax_scale,
                )
    else:
        out = F.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=causal and (attn_mask is None),
            scale=softmax_scale,
        )
    return out.transpose(1, 2).contiguous().to(out_dtype)


_PATCHED = False


def patch_wan_attention_if_needed() -> bool:
    """Patch wan.modules.attention & wan.modules.model to use SDPA when flash_attn is absent."""
    global _PATCHED
    ensure_causal_forcing_on_path()

    import wan.modules.attention as wan_attn

    if wan_attn.FLASH_ATTN_2_AVAILABLE or wan_attn.FLASH_ATTN_3_AVAILABLE:
        return False

    if not _PATCHED:
        wan_attn.flash_attention = sdpa_flash_attention_fallback
        wan_attn.attention = sdpa_flash_attention_fallback
        import wan.modules.model as wan_model

        wan_model.flash_attention = sdpa_flash_attention_fallback
        _PATCHED = True
    return True


def warp_t(u: torch.Tensor | float, shift: float = 6.0) -> torch.Tensor | float:
    """Warp unwarped time u in [0, 1] to noise level sigma in [0, 1] (0=clean, 1=noise)."""
    return (shift * u) / (1.0 + (shift - 1.0) * u)


def unwarp_t(sigma: torch.Tensor | float, shift: float = 6.0) -> torch.Tensor | float:
    """Inverse of warp_t: map noise level sigma in [0, 1] back to unwarped u in [0, 1]."""
    return sigma / (shift - (shift - 1.0) * sigma)


def make_shifted_grid(
    num_intervals: int = 128,
    shift: float = 6.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create K+1 monotonically increasing noise levels 0 = tau_0 < tau_1 < ... < tau_K = 1."""
    u = torch.linspace(0.0, 1.0, num_intervals + 1, device=device, dtype=dtype)
    return warp_t(u, shift=shift)
