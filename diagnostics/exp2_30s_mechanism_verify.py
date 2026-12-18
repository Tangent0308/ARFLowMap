"""Experiment 2: 30s DeepForcing Causal Verification on Case 4 (Tokyo Walk, clean) vs Case 7 (Pigeon, black bubbles).

1. Measure per-chunk (c=0..41) max|z|, std, spatial_HF, and temp_diff on Pure S1 vs Pure S2
   to verify whether 30s pigeon black bubbles are also in-distribution HF accumulation or true tail blowup.
2. Run 30s Hybrid [High-Noise S2 + Low-Noise S1] on BOTH Case 4 (Tokyo) and Case 7 (Pigeon):
   - Does removing S2 from low-noise steps eliminate the 20-30s pigeon black bubbles?
   - Does keeping S2 on high-noise steps STILL prevent S1's 30s framing drift on Tokyo Walk?
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_FORCING_ROOT = PROJECT_ROOT / "third_party" / "DeepForcing"
CAUSAL_FORCING_ROOT = PROJECT_ROOT / "third_party" / "Causal-Forcing"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DEEP_FORCING_ROOT))
if str(CAUSAL_FORCING_ROOT) not in sys.path:
    sys.path.append(str(CAUSAL_FORCING_ROOT))

import wan.modules.attention as df_attn
import wan.modules.model as df_model
from ar_flowmap.utils.sdpa_patch import sdpa_flash_attention_fallback
df_attn.flash_attention = sdpa_flash_attention_fallback
df_attn.attention = sdpa_flash_attention_fallback
df_model.flash_attention = sdpa_flash_attention_fallback

from ar_flowmap.inference.sample_30s_deepforcing import (
    build_deepforcing_model,
    forward_deepforcing_chunk,
)
from ar_flowmap.models.causal_wan_hooks import allocate_crossattn_cache, allocate_kv_cache
from ar_flowmap.models.piflow_policy import DiscreteVelocityHead
from ar_flowmap.utils.data import (
    decode_latents_to_uint8,
    encode_prompts,
    load_wan_text_encoder,
    load_wan_vae,
)


def load_df_piflow(ckpt_path: Path, wan_dir: Path, cfg, device: torch.device):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    m = build_deepforcing_model(
        wan_dir,
        local_attn_size=21, sink_size=10, budget=16, recent=4,
        num_frame_per_block=int(cfg.model.chunk_frames),
    )
    m.load_state_dict(ck["backbone_state_dict"], strict=True)
    m = m.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    head = DiscreteVelocityHead(
        dim=m.dim, out_dim=m.out_dim, patch_size=m.patch_size,
        num_intervals=int(cfg.model.num_intervals), shift=float(cfg.model.timestep_shift),
    ).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    head.load_state_dict(ck["policy_head_state_dict"], strict=True)
    return m, head


@torch.no_grad()
def sample_30s_hybrid(
    m1, h1, m2, h2,
    step_plan: List[str],
    pos_emb: torch.Tensor,
    seed: int = 0,
    num_latent_frames: int = 126,
    chunk_frames: int = 3,
    local_attn_size: int = 21,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    use_s1 = "s1" in step_plan
    use_s2 = "s2" in step_plan
    kv1 = allocate_kv_cache(1, num_blocks=30, max_seq_len=local_attn_size * 1560, device=device, dtype=torch.bfloat16) if use_s1 else None
    ca1 = allocate_crossattn_cache(1, num_blocks=30, device=device, dtype=torch.bfloat16) if use_s1 else None
    kv2 = allocate_kv_cache(1, num_blocks=30, max_seq_len=local_attn_size * 1560, device=device, dtype=torch.bfloat16) if use_s2 else None
    ca2 = allocate_crossattn_cache(1, num_blocks=30, device=device, dtype=torch.bfloat16) if use_s2 else None

    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, num_latent_frames, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)

    taus = h2.taus
    k_total = h2.num_intervals
    stride = k_total // 4
    chunks = []
    for c in range(num_latent_frames // chunk_frames):
        f0 = c * chunk_frames
        x = noise[:, f0 : f0 + chunk_frames].clone()
        for s_idx, which in enumerate(step_plan):
            gb = k_total - s_idx * stride
            ga = gb - stride
            m, h, kv, ca = (m1, h1, kv1, ca1) if which == "s1" else (m2, h2, kv2, ca2)
            dx = forward_deepforcing_chunk(
                m, x, float(taus[gb].item()), pos_emb, kv, ca, f0,
                policy_head=h, step_grid_b=gb, step_grid_a=ga,
            )
            x = x - dx
        chunks.append(x.float().cpu())
        if use_s1:
            forward_deepforcing_chunk(m1, x, 0.0, pos_emb, kv1, ca1, f0, policy_head=None)
        if use_s2:
            forward_deepforcing_chunk(m2, x, 0.0, pos_emb, kv2, ca2, f0, policy_head=None)

    return torch.cat(chunks, dim=1)


def per_chunk_metrics(z: torch.Tensor):
    num_c = z.shape[1] // 3
    k = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3) / 4.0
    maxz, hfs, tds = [], [], []
    for c in range(num_c):
        zc = z[:, c*3:(c+1)*3]
        maxz.append(zc.abs().max().item())
        flat = zc.reshape(-1, 1, 60, 104)
        hfs.append(F.conv2d(flat, k, padding=1).pow(2).mean().item())
        tds.append((zc[:, 1:] - zc[:, :-1]).pow(2).mean().item())
    return np.array(maxz), np.array(hfs), np.array(tds)


def main():
    device = torch.device("cuda:0")
    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts_30 = (PROJECT_ROOT / "third_party/DeepForcing/prompts/MovieGenVideoBench_extended.txt").read_text().splitlines()
    target_cases = [
        ("Case4_TokyoWalk (30s clean)", prompts_30[0]),
        ("Case7_Pigeon (30s black bubbles)", prompts_30[6]),
    ]

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device=device)
    embeds = [encode_prompts([pt], text_enc, tokenizer, device=device) for _, pt in target_cases]
    del text_enc, tokenizer
    torch.cuda.empty_cache()

    s1_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt"
    s2_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt"
    m1, h1 = load_df_piflow(s1_ckpt, wan_dir, cfg, device)
    m2, h2 = load_df_piflow(s2_ckpt, wan_dir, cfg, device)

    plans = [
        ("Pure S1 [S1,S1,S1,S1]", ["s1", "s1", "s1", "s1"]),
        ("Pure S2 [S2,S2,S2,S2]", ["s2", "s2", "s2", "s2"]),
        ("Hybrid [S2,S2,S2,S1]", ["s2", "s2", "s2", "s1"]),
        ("Hybrid [S2,S2,S1,S1]", ["s2", "s2", "s1", "s1"]),
    ]

    results = {}
    for (tag, _), emb in zip(target_cases, embeds):
        print(f"\n=== 30s DeepForcing: {tag} ===", flush=True)
        results[tag] = []
        for pname, pl in plans:
            z = sample_30s_hybrid(m1, h1, m2, h2, pl, emb, seed=0, device=device)
            mx, hf, td = per_chunk_metrics(z)
            print(
                f"  {pname:24s} | max|z| c0..9={mx[:10].max():.2f} c30..41={mx[30:].max():.2f} (|z|>5: {int((z.abs()>5).sum())}) | "
                f"HF c0..5={hf[:6].mean():.3f} -> c30..41={hf[30:].mean():.3f} ({hf[30:].mean()/hf[:6].mean():.2f}x) | "
                f"TD c0..5={td[:6].mean():.3f} -> c30..41={td[30:].mean():.3f}",
                flush=True,
            )
            results[tag].append((pname, z, mx, hf, td))

    del m1, h1, m2, h2
    torch.cuda.empty_cache()

    # Plot 42-chunk evolution curves (max|z|, HF, temp_diff) for Case 4 vs Case 7
    fig_c, axes_c = plt.subplots(2, 3, figsize=(16, 7.2), dpi=130)
    for row_i, (tag, _) in enumerate(target_cases):
        for pname, _, mx, hf, td in results[tag]:
            xs = np.arange(len(mx)) * 0.75  # ~0.75s per chunk
            axes_c[row_i, 0].plot(xs, mx, label=pname)
            axes_c[row_i, 1].plot(xs, hf, label=pname)
            axes_c[row_i, 2].plot(xs, td, label=pname)
        axes_c[row_i, 0].set_title(f"{tag}\nPer-Chunk max|z|")
        axes_c[row_i, 1].set_title("Per-Chunk Spatial HF (Laplacian^2)")
        axes_c[row_i, 2].set_title("Per-Chunk Temporal Diff (|z[f]-z[f-1]|^2)")
        for ci in range(3):
            axes_c[row_i, ci].set_xlabel("Time (s)")
            axes_c[row_i, ci].grid(alpha=0.3)
            if ci == 0:
                axes_c[row_i, ci].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "exp2_30s_curves.png", bbox_inches="tight")
    plt.close(fig_c)

    # Decode keyframes at t=0.5, 10, 20, 30s for both cases (4 rows = plans, 4 cols = times)
    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)
    times = [0.5, 10.0, 20.0, 30.0]
    for (tag, _), fname in zip(target_cases, ["exp2_30s_tokyo_hybrid.png", "exp2_30s_pigeon_hybrid.png"]):
        fig_v, axes_v = plt.subplots(4, 4, figsize=(17, 10.5), dpi=130)
        for ri, (pname, z, _, _, _) in enumerate(results[tag]):
            vid = decode_latents_to_uint8(z, vae, vae_scale)[0].numpy()
            for ci, ts in enumerate(times):
                fi = min(len(vid) - 1, int(round(ts * 16.0)))
                axes_v[ri, ci].imshow(vid[fi])
                if ri == 0:
                    axes_v[ri, ci].set_title(f"t = {ts:.1f}s", fontsize=11)
                if ci == 0:
                    axes_v[ri, ci].set_ylabel(pname, fontsize=9.5)
                axes_v[ri, ci].set_xticks([])
                axes_v[ri, ci].set_yticks([])
        plt.suptitle(f"Experiment 2: 30s DeepForcing Causal Hybrid Test — {tag}", fontsize=13, y=0.995)
        plt.tight_layout()
        plt.savefig(out_dir / fname, bbox_inches="tight")
        plt.close(fig_v)
        print(f"[OK] Saved {out_dir / fname}", flush=True)


if __name__ == "__main__":
    main()
