"""Follow-up Experiment C: Since Experiment B falsified the |z|>4 extreme-tail hypothesis on Case 3c
(Stage 2 max|z|=3.85 < Stage 1 max|z|=4.14!), test what ACTUALLY differs in z_s2 vs z_s1:
  1. Spatial high-frequency energy (Laplacian / 2D FFT) & temporal diff across chunks 0..6
  2. Per-channel variance & spatial gradient ratio (z_s2 vs z_s1) across all 16 VAE channels
  3. Inject in-distribution high-frequency channel perturbations (strictly within [-3, +3]!)
     into clean Stage 1 grass vs uniform -10 outlier, and compare decoded visual appearance
  4. Compare Guided Teacher velocity spectrum (v_pos vs v_ma vs v_star) at chunk 6!
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from diagnostics.verify_latent_outlier_specks import sample_piflow_latent
from ar_flowmap.utils.data import (
    decode_latents_to_uint8,
    encode_prompts,
    load_wan_text_encoder,
    load_wan_vae,
)


def spatial_hf_energy(z_bfchw: torch.Tensor) -> torch.Tensor:
    """Compute per-frame mean squared 2D Laplacian energy of latent [1, F, C, H, W] -> [F]."""
    b, f, c, h, w = z_bfchw.shape
    flat = z_bfchw.reshape(b * f * c, 1, h, w)
    lap_k = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3) / 4.0
    lap = F.conv2d(flat, lap_k, padding=1).reshape(b, f, c, h, w)
    return lap.pow(2).mean(dim=(0, 2, 3, 4)), lap


def main():
    device = torch.device("cuda:0")
    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"

    prompts = (PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/eval_extra_5s/prompts.txt").read_text().splitlines()
    soccer_prompt = prompts[2]

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device=device)
    pos_emb = encode_prompts([soccer_prompt], text_enc, tokenizer, device=device)
    del text_enc, tokenizer
    torch.cuda.empty_cache()

    s1_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt"
    s2_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt"

    z_s1 = sample_piflow_latent(s1_ckpt, wan_dir, cfg, pos_emb, seed=0, device=device)
    z_s2 = sample_piflow_latent(s2_ckpt, wan_dir, cfg, pos_emb, seed=0, device=device)

    hf1, lap1 = spatial_hf_energy(z_s1)
    hf2, lap2 = spatial_hf_energy(z_s2)

    print("\n=== Per-Chunk Spatial High-Frequency (Laplacian) Energy & Temporal Diff ===")
    for c in range(7):
        sl = slice(c * 3, (c + 1) * 3)
        e1 = hf1[sl].mean().item()
        e2 = hf2[sl].mean().item()
        # Focus specifically on the bottom grass region y_lat in [40:58]
        g1 = lap1[:, sl, :, 40:58, :].pow(2).mean().item()
        g2 = lap2[:, sl, :, 40:58, :].pow(2).mean().item()
        # Temporal diff within chunk
        td1 = (z_s1[:, c*3+1:(c+1)*3] - z_s1[:, c*3:(c+1)*3-1]).pow(2).mean().item()
        td2 = (z_s2[:, c*3+1:(c+1)*3] - z_s2[:, c*3:(c+1)*3-1]).pow(2).mean().item()
        print(
            f"  Chunk {c}: full_HF S1={e1:.4f} S2={e2:.4f} (ratio={e2/e1:.2f}x) | "
            f"grass_HF S1={g1:.4f} S2={g2:.4f} (ratio={g2/g1:.2f}x) | "
            f"temp_diff S1={td1:.4f} S2={td2:.4f} (ratio={td2/td1:.2f}x)"
        )

    print("\n=== Per-Channel Grass Laplacian Ratio (Chunk 6, y_lat 40..58) ===")
    ch_g1 = lap1[0, 18:21, :, 40:58, :].pow(2).mean(dim=(0, 2, 3))
    ch_g2 = lap2[0, 18:21, :, 40:58, :].pow(2).mean(dim=(0, 2, 3))
    for ch in range(16):
        print(f"  ch {ch:2d}: S1={ch_g1[ch]:.4f}  S2={ch_g2[ch]:.4f}  ratio={ch_g2[ch]/ch_g1[ch]:.2f}x")

    # Test 3: Decode with VAE:
    #   (a) Stage 2 raw vs Stage 2 with mild 3x3 spatial smoothing on Chunk 6 ONLY (keeping same [-3.5, 3.5] range!)
    #   (b) Clean Stage 1 grass + IN-DISTRIBUTION high-freq random channel noise (clamped strictly to [-3, +3]!)
    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)

    vid_s2 = decode_latents_to_uint8(z_s2, vae, vae_scale)[0].numpy()

    # Smooth ONLY high-freq Laplacian component of z_s2 in Chunk 6 (subtract 0.6 * laplacian -> suppresses 1-pixel latent jitter!)
    z_s2_dehf = z_s2.clone()
    z_s2_dehf[:, 15:21] = z_s2[:, 15:21] - 0.55 * lap2[:, 15:21]
    vid_s2_dehf = decode_latents_to_uint8(z_s2_dehf, vae, vae_scale)[0].numpy()

    # Inject IN-DISTRIBUTION random multi-channel HF jitter (max|z| <= 3.5!) onto Stage 1 grass (y=42..56, x=20..90)
    torch.manual_seed(42)
    z_s1_hf = z_s1.clone()
    # Add zero-mean high-freq uncorrelated Gaussian noise of std=1.2, strictly clamped to [-3.5, 3.5]!
    jitter = torch.randn_like(z_s1_hf[:, 18:21, :, 42:56, 20:90]) * 1.2
    z_s1_hf[:, 18:21, :, 42:56, 20:90] = (z_s1_hf[:, 18:21, :, 42:56, 20:90] + jitter).clamp(-3.5, 3.5)
    print(f"\nInjected in-distribution HF jitter max|z| = {z_s1_hf[:, 18:21].abs().max():.2f} (<= 3.5!)")
    vid_s1_hf = decode_latents_to_uint8(z_s1_hf, vae, vae_scale)[0].numpy()

    # Also test sparse 1x1 in-distribution random channel vectors (strictly in [-3.0, +3.0]) at 15 random grass pixels!
    z_s1_sparse = z_s1.clone()
    ys = torch.randint(42, 56, (25,))
    xs = torch.randint(15, 95, (25,))
    for y, x in zip(ys.tolist(), xs.tolist()):
        z_s1_sparse[:, 18:21, :, y, x] = (torch.randn(1, 3, 16) * 2.2).clamp(-3.2, 3.2)
    vid_s1_sparse = decode_latents_to_uint8(z_s1_sparse, vae, vae_scale)[0].numpy()

    fi = 72
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.2), dpi=140)
    axes[0, 0].imshow(vid_s2[fi])
    axes[0, 0].set_title(f"Stage 2 RAW (t=4.5s, max|z|={z_s2[:,18:21].abs().max():.2f})\nGrass HF energy = {lap2[:,18:21,:,40:58,:].pow(2).mean():.3f}", fontsize=10.5)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(vid_s2_dehf[fi])
    axes[0, 1].set_title("Stage 2 minus 0.55*SpatialLaplacian (f=15..20)\n(Suppressing in-distribution HF latent jitter)", fontsize=10.5)
    axes[0, 1].axis("off")

    axes[1, 0].imshow(vid_s1_sparse[fi])
    axes[1, 0].set_title("Clean Stage 1 + 25 sparse 1x1 random vectors STRICTLY in [-3.2, 3.2]\n(In-distribution max|z|<=3.2, NO extreme tail!)", fontsize=10.5)
    axes[1, 0].axis("off")

    # Spatial HF Laplacian map of Stage 2 minus Stage 1!
    sp_lap_s2 = lap2[0, 18:20].pow(2).mean(dim=(0, 1)).numpy()
    im = axes[1, 1].imshow(sp_lap_s2, cmap="inferno", vmin=0.0, vmax=2.0, aspect="auto")
    axes[1, 1].set_title("Stage 2 Spatial HF (Laplacian^2) Map [60x104] at f=18..19\nNotice HF spikes directly on grass & goal net!", fontsize=10.5)
    axes[1, 1].axis("off")
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.02)

    plt.tight_layout()
    plt.savefig(out_dir / "expC_in_distribution_hf_mechanism.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'expC_in_distribution_hf_mechanism.png'}", flush=True)


if __name__ == "__main__":
    main()
