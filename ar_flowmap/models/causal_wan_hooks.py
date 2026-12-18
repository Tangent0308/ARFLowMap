"""Causal Wan2.1-1.3B wrapper with block-l feature extraction, patch-wise soft skip, and read-only KV-cache."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ar_flowmap.utils.sdpa_patch import (
    ensure_causal_forcing_on_path,
    patch_wan_attention_if_needed,
)

ensure_causal_forcing_on_path()
patch_wan_attention_if_needed()

from wan.modules.attention import attention as wan_attention
from wan.modules.causal_model import CausalWanModel, causal_rope_apply
from wan.modules.model import sinusoidal_embedding_1d


def _safe_torch_load(path: str | Path) -> Any:
    return torch.load(str(path), map_location="cpu", weights_only=True)


def load_causal_wan_state_dict(ckpt_path: str | Path, prefer_ema: bool = False) -> Dict[str, torch.Tensor]:
    """Load and normalize state dict from Causal-Forcing / Self-Forcing checkpoints."""
    ckpt = _safe_torch_load(ckpt_path)
    if isinstance(ckpt, dict):
        if prefer_ema and "generator_ema" in ckpt:
            sd = ckpt["generator_ema"]
        elif "generator" in ckpt:
            sd = ckpt["generator"]
        elif "generator_ema" in ckpt:
            sd = ckpt["generator_ema"]
        elif "model" in ckpt:
            sd = ckpt["model"]
        elif "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        else:
            sd = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format at {ckpt_path}: {type(ckpt)}")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        new_k = k
        for prefix in (
            "module.",
            "generator.model._fsdp_wrapped_module.",
            "model._fsdp_wrapped_module.",
            "_fsdp_wrapped_module.",
            "generator.model.",
            "model.",
        ):
            if new_k.startswith(prefix):
                new_k = new_k[len(prefix):]
        cleaned[new_k] = v
    return cleaned


def load_causal_wan_model(
    wan_base_dir: str | Path,
    ckpt_path: Optional[str | Path] = None,
    num_frame_per_block: int = 3,
    local_attn_size: int = -1,
    sink_size: int = 0,
    prefer_ema: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    load_base_weights: bool = False,
) -> CausalWanModel:
    """Instantiate CausalWanModel from Wan2.1-T2V-1.3B config.json and optionally load AR checkpoint.

    When `load_base_weights=False` (default when loading an AR checkpoint or Stage 1/2 state dict),
    skips reading the 5.3GB base safetensors and constructs directly from config.json (10x faster).
    """
    wan_base = Path(wan_base_dir)
    if load_base_weights and ckpt_path is None:
        model = CausalWanModel.from_pretrained(
            str(wan_base),
            local_attn_size=local_attn_size,
            sink_size=sink_size,
        )
    else:
        with open(wan_base / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
        init_kwargs = {k: v for k, v in cfg.items() if not k.startswith("_")}
        init_kwargs["local_attn_size"] = local_attn_size
        init_kwargs["sink_size"] = sink_size
        model = CausalWanModel(**init_kwargs)

    model.num_frame_per_block = num_frame_per_block
    model.independent_first_frame = False

    if ckpt_path is not None:
        sd = load_causal_wan_state_dict(ckpt_path, prefer_ema=prefer_ema)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(
                f"[load_causal_wan_model] Loaded {ckpt_path} | "
                f"missing={len(missing)} ({missing[:5]}), unexpected={len(unexpected)} ({unexpected[:5]})"
            )

    model.to(dtype=dtype)
    return model


def allocate_kv_cache(
    batch_size: int,
    num_blocks: int = 30,
    max_seq_len: int = 32760,
    num_heads: int = 12,
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> List[Dict[str, torch.Tensor]]:
    """Allocate per-layer self-attention KV cache matching CausalWanModel."""
    return [
        {
            "k": torch.zeros([batch_size, max_seq_len, num_heads, head_dim], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, max_seq_len, num_heads, head_dim], dtype=dtype, device=device),
            "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
            "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
        }
        for _ in range(num_blocks)
    ]


def allocate_crossattn_cache(
    batch_size: int,
    num_blocks: int = 30,
    text_len: int = 512,
    num_heads: int = 12,
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> List[Dict[str, Any]]:
    """Allocate per-layer cross-attention KV cache matching CausalWanModel."""
    return [
        {
            "k": torch.zeros([batch_size, text_len, num_heads, head_dim], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, text_len, num_heads, head_dim], dtype=dtype, device=device),
            "is_init": False,
        }
        for _ in range(num_blocks)
    ]


def reset_kv_cache(kv_cache: List[Dict[str, torch.Tensor]]) -> None:
    for layer in kv_cache:
        layer["global_end_index"].zero_()
        layer["local_end_index"].zero_()


def reset_crossattn_cache(crossattn_cache: List[Dict[str, Any]]) -> None:
    for layer in crossattn_cache:
        layer["is_init"] = False


def _self_attn_readonly_kv(
    self_attn: nn.Module,
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    kv_cache_layer: Dict[str, torch.Tensor],
    current_start: int,
    history_len: int,
) -> torch.Tensor:
    """Run CausalWanSelfAttention attending to read-only history KV[:history_len] + current chunk."""
    b, s, n, d = x.shape[0], x.shape[1], self_attn.num_heads, self_attn.head_dim
    q = self_attn.norm_q(self_attn.q(x)).view(b, s, n, d)
    k = self_attn.norm_k(self_attn.k(x)).view(b, s, n, d)
    v = self_attn.v(x).view(b, s, n, d)

    frame_seqlen = math.prod(grid_sizes[0][1:].tolist())
    current_start_frame = current_start // frame_seqlen
    roped_q = causal_rope_apply(q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
    roped_k = causal_rope_apply(k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)

    if history_len > 0:
        hist_start = max(0, history_len + s - self_attn.max_attention_size)
        hist_k = kv_cache_layer["k"][:, hist_start:history_len].to(v.dtype)
        hist_v = kv_cache_layer["v"][:, hist_start:history_len].to(v.dtype)
        if hist_k.shape[0] != b:
            assert b % hist_k.shape[0] == 0, f"Batch {b} not divisible by cache batch {hist_k.shape[0]}"
            repeat_factor = b // hist_k.shape[0]
            hist_k = hist_k.repeat_interleave(repeat_factor, dim=0)
            hist_v = hist_v.repeat_interleave(repeat_factor, dim=0)
        full_k = torch.cat([hist_k, roped_k], dim=1)
        full_v = torch.cat([hist_v, v], dim=1)
    else:
        full_k = roped_k
        full_v = v

    out = wan_attention(roped_q, full_k, full_v)
    return self_attn.o(out.flatten(2))


def _block_forward_readonly_kv(
    block: nn.Module,
    x: torch.Tensor,
    e: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    context: torch.Tensor,
    kv_cache_layer: Dict[str, torch.Tensor],
    crossattn_cache_layer: Optional[Dict[str, Any]],
    current_start: int,
    history_len: int,
) -> torch.Tensor:
    """Single CausalWanAttentionBlock forward using read-only history KV cache."""
    num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
    e_chunks = (block.modulation.unsqueeze(1) + e).chunk(6, dim=2)

    normed = (block.norm1(x).unflatten(1, (num_frames, frame_seqlen)) * (1 + e_chunks[1]) + e_chunks[0]).flatten(1, 2)
    y = _self_attn_readonly_kv(
        block.self_attn, normed, grid_sizes, freqs, kv_cache_layer, current_start, history_len
    )
    x = x + (y.unflatten(1, (num_frames, frame_seqlen)) * e_chunks[2]).flatten(1, 2)

    if crossattn_cache_layer is not None and crossattn_cache_layer["is_init"]:
        ca_k = crossattn_cache_layer["k"]
        ca_v = crossattn_cache_layer["v"]
        if ca_k.shape[0] != x.shape[0]:
            rep = x.shape[0] // ca_k.shape[0]
            ca_cache = {
                "is_init": True,
                "k": ca_k.repeat_interleave(rep, dim=0),
                "v": ca_v.repeat_interleave(rep, dim=0),
            }
        else:
            ca_cache = crossattn_cache_layer
        x = x + block.cross_attn(block.norm3(x), context, None, crossattn_cache=ca_cache)
    else:
        x = x + block.cross_attn(block.norm3(x), context, None, crossattn_cache=None)

    y_ffn = block.ffn(
        (block.norm2(x).unflatten(1, (num_frames, frame_seqlen)) * (1 + e_chunks[4]) + e_chunks[3]).flatten(1, 2)
    )
    x = x + (y_ffn.unflatten(1, (num_frames, frame_seqlen)) * e_chunks[5]).flatten(1, 2)
    return x


class CausalWanFlowWrapper(nn.Module):
    """High-level wrapper around CausalWanModel for AR FlowMap distillation.

    Video latent layout: [B, F, C, H, W] (e.g. [B, 21, 16, 60, 104] or [B, 3, 16, 60, 104]).
    Timestep `sigma` is in [0, 1] (0=clean, 1=noise); internally multiplied by 1000.0.
    """

    def __init__(self, model: CausalWanModel, seq_len: int = 32760, frame_seq_len: int = 1560):
        super().__init__()
        self.model = model
        self.seq_len = seq_len
        self.frame_seq_len = frame_seq_len

    def _prepare_tokens_and_cond(
        self,
        latents: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
        extra_time_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        device = m.patch_embedding.weight.device
        dtype = m.patch_embedding.weight.dtype
        if m.freqs.device != device:
            m.freqs = m.freqs.to(device)

        x_bcfhw = latents.permute(0, 2, 1, 3, 4).to(device=device, dtype=dtype)
        b, _, f, _, _ = x_bcfhw.shape
        sigma_bf = sigma.unsqueeze(1).expand(b, f) if sigma.ndim == 1 else sigma
        t_scaled = sigma_bf.to(device=device, dtype=torch.float32) * 1000.0

        x_patch = m.patch_embedding(x_bcfhw)
        grid_sizes = torch.tensor(x_patch.shape[2:], dtype=torch.long).unsqueeze(0).expand(b, -1).contiguous()
        x_tok = x_patch.flatten(2).transpose(1, 2).contiguous()
        seq_lens = torch.full((b,), x_tok.size(1), dtype=torch.long)

        e = m.time_embedding(sinusoidal_embedding_1d(m.freq_dim, t_scaled.flatten()).type_as(x_tok))
        if extra_time_emb is not None:
            e = e + extra_time_emb.to(device=e.device, dtype=e.dtype)
        e0 = m.time_projection(e).unflatten(1, (6, m.dim)).unflatten(0, (b, f))

        pe = prompt_embeds.to(device=device, dtype=dtype)
        if pe.shape[1] < m.text_len:
            pad = pe.new_zeros(pe.shape[0], m.text_len - pe.shape[1], pe.shape[2])
            pe = torch.cat([pe, pad], dim=1)
        elif pe.shape[1] > m.text_len:
            pe = pe[:, : m.text_len]
        if pe.shape[0] != b:
            assert b % pe.shape[0] == 0
            pe = pe.repeat_interleave(b // pe.shape[0], dim=0)
        context = m.text_embedding(pe)

        return x_tok, e, e0, context, grid_sizes, seq_lens

    def _run_head_and_unpatchify(
        self,
        x_tok: torch.Tensor,
        e: torch.Tensor,
        grid_sizes: torch.Tensor,
        b: int,
        f: int,
        custom_head_fn=None,
    ) -> torch.Tensor:
        m = self.model
        e_head = e.unflatten(0, (b, f)).unsqueeze(2)
        if custom_head_fn is not None:
            return custom_head_fn(x_tok, e_head, grid_sizes)
        x_out = m.head(x_tok, e_head)
        x_flat = x_out.flatten(1, 2)
        out_list = m.unpatchify(x_flat, grid_sizes)
        out = torch.stack(out_list, dim=0)
        return out.permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def cache_clean_chunk(
        self,
        clean_chunk: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: List[Dict[str, Any]],
        current_start_frame: int,
        context_sigma: float = 0.0,
    ) -> None:
        """Write a clean chunk [B, F_c, C, H, W] into kv_cache at current_start_frame."""
        b, f_c = clean_chunk.shape[:2]
        sigma = torch.full((b, f_c), context_sigma, device=clean_chunk.device, dtype=torch.float32)
        x_tok, _, e0, context, grid_sizes, seq_lens = self._prepare_tokens_and_cond(
            clean_chunk, sigma, prompt_embeds
        )
        current_start = current_start_frame * self.frame_seq_len
        for block_idx, block in enumerate(self.model.blocks):
            x_tok = block(
                x_tok,
                e=e0,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.model.freqs,
                context=context,
                context_lens=None,
                block_mask=None,
                kv_cache=kv_cache[block_idx],
                crossattn_cache=crossattn_cache[block_idx],
                current_start=current_start,
                cache_start=current_start,
            )

    @torch.no_grad()
    def cache_clean_video_prefix(
        self,
        clean_video: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: List[Dict[str, Any]],
        num_chunks_to_cache: Optional[int] = None,
        chunk_frames: int = 3,
        context_sigma: float = 0.0,
    ) -> None:
        """Populate KV cache sequentially for chunks 0 .. num_chunks_to_cache-1."""
        reset_kv_cache(kv_cache)
        reset_crossattn_cache(crossattn_cache)
        total_chunks = clean_video.shape[1] // chunk_frames
        if num_chunks_to_cache is None:
            num_chunks_to_cache = max(0, total_chunks - 1)
        for c in range(num_chunks_to_cache):
            f0 = c * chunk_frames
            self.cache_clean_chunk(
                clean_video[:, f0 : f0 + chunk_frames],
                prompt_embeds,
                kv_cache,
                crossattn_cache,
                current_start_frame=f0,
                context_sigma=context_sigma,
            )

    def forward_chunk_readonly_kv(
        self,
        noisy_chunk: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict[str, Any]]],
        current_start_frame: int,
        return_block_idx: Optional[int] = None,
        soft_skip_block_idx: Optional[int] = None,
        soft_skip_weight: Optional[torch.Tensor] = None,
        return_pre_head: bool = False,
        custom_head_fn=None,
        extra_time_emb: Optional[torch.Tensor] = None,
    ) -> Any:
        """Forward a chunk [B_q, F_c, C, H, W] against read-only history KV[:current_start_frame]."""
        m = self.model
        b, f_c = noisy_chunk.shape[:2]
        x_tok, e, e0, context, grid_sizes, _ = self._prepare_tokens_and_cond(
            noisy_chunk, sigma, prompt_embeds, extra_time_emb=extra_time_emb
        )
        current_start = current_start_frame * self.frame_seq_len
        history_len = current_start

        captured_feat: Optional[torch.Tensor] = None

        for block_idx, block in enumerate(m.blocks):
            z_skip = x_tok if (soft_skip_block_idx is not None and block_idx == soft_skip_block_idx) else None
            ca_layer = crossattn_cache[block_idx] if crossattn_cache is not None else None

            ckpt_stride = getattr(m, "checkpoint_every", 1)
            use_ckpt = torch.is_grad_enabled() and m.gradient_checkpointing and (block_idx % ckpt_stride == 0)
            if use_ckpt:
                x_tok = torch.utils.checkpoint.checkpoint(
                    _block_forward_readonly_kv,
                    block,
                    x_tok,
                    e0,
                    grid_sizes,
                    m.freqs,
                    context,
                    kv_cache[block_idx],
                    ca_layer,
                    current_start,
                    history_len,
                    use_reentrant=False,
                )
            else:
                x_tok = _block_forward_readonly_kv(
                    block,
                    x_tok,
                    e0,
                    grid_sizes,
                    m.freqs,
                    context,
                    kv_cache[block_idx],
                    ca_layer,
                    current_start,
                    history_len,
                )

            if z_skip is not None and soft_skip_weight is not None:
                u = soft_skip_weight.to(device=x_tok.device, dtype=x_tok.dtype)
                if u.ndim == 2:
                    u = u.unsqueeze(-1)
                x_tok = x_tok + u * (z_skip - x_tok)

            if return_block_idx is not None and block_idx == return_block_idx:
                captured_feat = x_tok.detach()

        if return_pre_head:
            e_head = e.unflatten(0, (b, f_c)).unsqueeze(2)
            out = (x_tok, e_head, grid_sizes)
        else:
            out = self._run_head_and_unpatchify(x_tok, e, grid_sizes, b, f_c, custom_head_fn=custom_head_fn)

        if return_block_idx is not None:
            return out, captured_feat
        return out

    def forward_teacher_forcing_packed(
        self,
        noisy_video: torch.Tensor,
        clean_video: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
        context_sigma: float = 0.0,
        return_block_idx: Optional[int] = None,
        soft_skip_block_idx: Optional[int] = None,
        soft_skip_weight: Optional[torch.Tensor] = None,
        return_pre_head: bool = False,
        custom_head_fn=None,
    ) -> Any:
        """Packed Teacher-Forcing forward over all 7 chunks simultaneously via FlexAttention."""
        m = self.model
        b, f = noisy_video.shape[:2]
        device = m.patch_embedding.weight.device
        dtype = m.patch_embedding.weight.dtype
        if m.freqs.device != device:
            m.freqs = m.freqs.to(device)

        h_p = noisy_video.shape[-2] // m.patch_size[1]
        w_p = noisy_video.shape[-1] // m.patch_size[2]
        frame_seqlen = h_p * w_p
        mask_key = (f, frame_seqlen, m.num_frame_per_block, str(device))
        if getattr(self, "_tf_mask_key", None) != mask_key:
            self._tf_block_mask = m._prepare_teacher_forcing_mask(
                device=device,
                num_frames=f,
                frame_seqlen=frame_seqlen,
                num_frame_per_block=m.num_frame_per_block,
            )
            self._tf_mask_key = mask_key

        x_noisy, e_noisy, e0_noisy, context, grid_sizes, seq_lens = self._prepare_tokens_and_cond(
            noisy_video, sigma, prompt_embeds
        )

        clean_bcfhw = clean_video.permute(0, 2, 1, 3, 4).to(device=device, dtype=dtype)
        clean_patch = m.patch_embedding(clean_bcfhw)
        x_clean = clean_patch.flatten(2).transpose(1, 2).contiguous()

        aug_t = torch.full((b, f), context_sigma * 1000.0, device=device, dtype=torch.float32)
        e_clean = m.time_embedding(sinusoidal_embedding_1d(m.freq_dim, aug_t.flatten()).type_as(x_clean))
        e0_clean = m.time_projection(e_clean).unflatten(1, (6, m.dim)).unflatten(0, (b, f))

        half_len = x_noisy.shape[1]
        x = torch.cat([x_clean, x_noisy], dim=1)
        e0 = torch.cat([e0_clean, e0_noisy], dim=1)

        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=m.freqs,
            context=context,
            context_lens=None,
            block_mask=self._tf_block_mask,
        )

        def _custom_fwd(module):
            def fn(*inputs, **kw):
                return module(*inputs, **kw)
            return fn

        captured_feat: Optional[torch.Tensor] = None
        for block_idx, block in enumerate(m.blocks):
            z_skip_noisy = (
                x[:, half_len:] if (soft_skip_block_idx is not None and block_idx == soft_skip_block_idx) else None
            )
            if torch.is_grad_enabled() and m.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    _custom_fwd(block), x, **kwargs, use_reentrant=False
                )
            else:
                x = block(x, **kwargs)

            if z_skip_noisy is not None and soft_skip_weight is not None:
                u = soft_skip_weight.to(device=x.device, dtype=x.dtype)
                if u.ndim == 2:
                    u = u.unsqueeze(-1)
                x_clean_part = x[:, :half_len]
                x_noisy_part = x[:, half_len:]
                x_noisy_mixed = x_noisy_part + u * (z_skip_noisy - x_noisy_part)
                x = torch.cat([x_clean_part, x_noisy_mixed], dim=1)

            if return_block_idx is not None and block_idx == return_block_idx:
                captured_feat = x[:, half_len:].detach()

        x_out_tok = x[:, half_len:]
        if return_pre_head:
            e_head = e_noisy.unflatten(0, (b, f)).unsqueeze(2)
            out = (x_out_tok, e_head, grid_sizes)
        else:
            out = self._run_head_and_unpatchify(
                x_out_tok, e_noisy, grid_sizes, b, f, custom_head_fn=custom_head_fn
            )

        if return_block_idx is not None:
            return out, captured_feat
        return out

    def forward(self, mode: str = "tf_packed", **kwargs):
        """Unified forward entrypoint so PyTorch DDP intercepts gradient-tracked calls."""
        if mode == "tf_packed":
            return self.forward_teacher_forcing_packed(**kwargs)
        if mode == "chunk_readonly_kv":
            return self.forward_chunk_readonly_kv(**kwargs)
        raise ValueError(f"Unknown CausalWanFlowWrapper mode: {mode}")
