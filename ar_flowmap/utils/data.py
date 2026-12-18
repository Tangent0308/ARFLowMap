"""Dataset loaders for Wan2.1-14B synthetic tar shards and VidProM/VBench prompts."""

from __future__ import annotations

import glob
import io
import os
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from ar_flowmap.utils.sdpa_patch import (
    WAN_DEFAULT_NEGATIVE_PROMPT,
    ensure_causal_forcing_on_path,
)


class WanTarShardDataset(Dataset):
    """Random-access Dataset over worstcoder/Wan_datasets WebDataset tar shards.

    Each tar sample contains:
      - `<id>.latent.pt`: [16, 21, 60, 104] bfloat16 (permuted to [21, 16, 60, 104] on return)
      - `<id>.embed.pt`:  [512, 4096] bfloat16 (pre-encoded umT5-XXL embedding)
      - `<id>.prompt.txt`: UTF-8 prompt string

    Uses per-worker cached TarFile handles + byte offsets so multi-worker DataLoader
    is fast and deterministic under DistributedSampler without keeping 20GB in RAM.
    """

    def __init__(
        self,
        shard_pattern: str,
        max_samples: Optional[int] = None,
        return_prompt: bool = True,
    ):
        super().__init__()
        self.shard_paths = sorted(glob.glob(shard_pattern, recursive=True))
        if not self.shard_paths:
            raise FileNotFoundError(f"No tar shards matched pattern: {shard_pattern}")
        self.return_prompt = return_prompt

        # Index (shard_idx, latent_member, embed_member, prompt_member)
        self.index: List[Tuple[int, tarfile.TarInfo, tarfile.TarInfo, Optional[tarfile.TarInfo]]] = []
        for s_idx, sp in enumerate(self.shard_paths):
            grouped: Dict[str, Dict[str, tarfile.TarInfo]] = {}
            with tarfile.open(sp, "r") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    if m.name.endswith(".latent.pt"):
                        key = m.name[: -len(".latent.pt")]
                        grouped.setdefault(key, {})["latent"] = m
                    elif m.name.endswith(".embed.pt"):
                        key = m.name[: -len(".embed.pt")]
                        grouped.setdefault(key, {})["embed"] = m
                    elif m.name.endswith(".prompt.txt"):
                        key = m.name[: -len(".prompt.txt")]
                        grouped.setdefault(key, {})["prompt"] = m
            for key in sorted(grouped.keys()):
                rec = grouped[key]
                if "latent" in rec and "embed" in rec:
                    self.index.append((s_idx, rec["latent"], rec["embed"], rec.get("prompt")))
                    if max_samples is not None and len(self.index) >= max_samples:
                        break
            if max_samples is not None and len(self.index) >= max_samples:
                break

        self._handles: Dict[int, tarfile.TarFile] = {}

    def _get_handle(self, shard_idx: int) -> tarfile.TarFile:
        # Lazily open per worker process (safe across fork)
        pid = os.getpid()
        if getattr(self, "_pid", None) != pid:
            self._handles = {}
            self._pid = pid
        if shard_idx not in self._handles:
            self._handles[shard_idx] = tarfile.open(self.shard_paths[shard_idx], "r")
        return self._handles[shard_idx]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        s_idx, m_lat, m_emb, m_txt = self.index[idx]
        tf = self._get_handle(s_idx)

        lat_bytes = tf.extractfile(m_lat).read()
        emb_bytes = tf.extractfile(m_emb).read()

        # weights_only=True strictly enforced
        latent = torch.load(io.BytesIO(lat_bytes), map_location="cpu", weights_only=True)
        embed = torch.load(io.BytesIO(emb_bytes), map_location="cpu", weights_only=True)

        # Normalize latent shape to [F=21, C=16, H=60, W=104]
        if latent.ndim == 4 and latent.shape[0] == 16 and latent.shape[1] == 21:
            latent = latent.permute(1, 0, 2, 3).contiguous()
        elif latent.ndim == 5 and latent.shape[0] == 1:
            latent = latent.squeeze(0)
            if latent.shape[0] == 16 and latent.shape[1] == 21:
                latent = latent.permute(1, 0, 2, 3).contiguous()

        out: Dict[str, object] = {
            "latent": latent,
            "prompt_embeds": embed,
            "idx": idx,
        }
        if self.return_prompt:
            if m_txt is not None:
                out["prompt"] = tf.extractfile(m_txt).read().decode("utf-8", errors="replace").strip()
            else:
                out["prompt"] = ""
        return out


class PromptListDataset(Dataset):
    """Simple line-based prompt dataset (VidProM extended / VBench / MovieGen)."""

    def __init__(self, prompt_file: str | Path, max_prompts: Optional[int] = None):
        super().__init__()
        with open(str(prompt_file), "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if max_prompts is not None:
            lines = lines[:max_prompts]
        self.prompts = lines

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {"prompt": self.prompts[idx], "idx": idx}


def load_wan_text_encoder(wan_base_dir: str | Path, device: torch.device | str = "cuda"):
    """Load Wan2.1 umT5-XXL text encoder cleanly with explicit base directory (no cwd dependency)."""
    ensure_causal_forcing_on_path()
    from wan.modules.t5 import umt5_xxl
    from wan.modules.tokenizers import HuggingfaceTokenizer

    wan_base = Path(wan_base_dir)
    enc = umt5_xxl(
        encoder_only=True,
        return_tokenizer=False,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    ).eval().requires_grad_(False)
    sd = torch.load(
        str(wan_base / "models_t5_umt5-xxl-enc-bf16.pth"),
        map_location="cpu",
        weights_only=True,
    )
    enc.load_state_dict(sd)
    enc.to(device=device)

    tokenizer = HuggingfaceTokenizer(
        name=str(wan_base / "google" / "umt5-xxl") + "/",
        seq_len=512,
        clean="whitespace",
    )
    return enc, tokenizer


@torch.no_grad()
def encode_prompts(
    prompts: List[str],
    text_encoder,
    tokenizer,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Encode a list of text prompts to [B, 512, 4096] bfloat16 tensor with zero-padded tail."""
    ids, mask = tokenizer(prompts, return_mask=True, add_special_tokens=True)
    ids = ids.to(device)
    mask = mask.to(device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    context = text_encoder(ids, mask)
    for u, v in zip(context, seq_lens):
        u[v:] = 0.0
    return context.to(torch.bfloat16)


def get_or_create_negative_embed(
    cache_path: str | Path,
    wan_base_dir: str | Path,
    negative_prompt: str = WAN_DEFAULT_NEGATIVE_PROMPT,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Load cached [1, 512, 4096] negative prompt embedding or compute and save it."""
    p = Path(cache_path)
    if p.exists():
        return torch.load(str(p), map_location="cpu", weights_only=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    enc, tok = load_wan_text_encoder(wan_base_dir, device=device)
    emb = encode_prompts([negative_prompt], enc, tok, device=device).cpu()
    torch.save(emb, str(p))
    del enc
    torch.cuda.empty_cache()
    return emb


def load_wan_vae(wan_base_dir: str | Path, device: torch.device | str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """Load Wan2.1 VAE with explicit base directory and weights_only=True."""
    ensure_causal_forcing_on_path()
    from wan.modules.vae import WanVAE_

    wan_base = Path(wan_base_dir)
    cfg = dict(
        dim=96,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
    )
    with torch.device("meta"):
        vae = WanVAE_(**cfg)
    sd = torch.load(str(wan_base / "Wan2.1_VAE.pth"), map_location="cpu", weights_only=True)
    vae.load_state_dict(sd, assign=True)
    vae.eval().requires_grad_(False).to(device=device, dtype=dtype)

    mean = torch.tensor(
        [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        ],
        dtype=dtype,
        device=device,
    )
    std = torch.tensor(
        [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        ],
        dtype=dtype,
        device=device,
    )
    return vae, (mean, 1.0 / std)


@torch.no_grad()
def decode_latents_to_uint8(
    latents_bfchw: torch.Tensor,
    vae,
    vae_scale: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Decode [B, F, 16, 60, 104] latents to uint8 [B, T_pix, H, W, 3] video tensor on CPU."""
    zs = latents_bfchw.permute(0, 2, 1, 3, 4).to(device=vae_scale[0].device, dtype=vae_scale[0].dtype)
    videos = []
    for u in zs:
        dec = vae.decode(u.unsqueeze(0), vae_scale).float().clamp_(-1.0, 1.0).squeeze(0)  # [3, T, H, W]
        vid = ((dec * 0.5 + 0.5) * 255.0).round().to(torch.uint8).permute(1, 2, 3, 0).cpu()
        videos.append(vid)
    return torch.stack(videos, dim=0)
