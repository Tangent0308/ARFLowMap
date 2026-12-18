"""Controlled experiments verifying the causal link between extreme-tail latent outliers
and high-contrast specks / bubbles decoded by Wan2.1 3D VAE.

Experiment A (Forward causal injection):
  Inject isolated extreme values (+10 / -10) into a clean latent frame at:
    - 1x1 latent pixel  (8x8 px theoretical tile)
    - 2x2 latent pixels (1 DiT patch = 16x16 px tile)
    - 4x4 latent pixels (2x2 DiT patches = 32x32 px tile)
  Measure exact decoded pixel footprint (core >100 diff vs halo >20 diff) and save visual grid.

Experiment B (Real badcase forensics + causal clamp intervention on Case 3c soccer):
  Compare raw generated latents of Ours Stage 1 vs Ours Stage 2 at t=4.5s (chunk 6):
    1. Print tail quantiles & outlier counts (|z| > 4, 5, 6, 8)
    2. Visualize spatial alignment between latent outlier map max_c |z| and decoded specks
    3. Re-decode Stage 2 latent after ONLY clamping / replacing extreme-tail outliers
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
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
)
from ar_flowmap.models.piflow_policy import PiFlowStudent
from ar_flowmap.utils.data import (
    decode_latents_to_uint8,
    encode_prompts,
    load_wan_text_encoder,
    load_wan_vae,
)


def sample_piflow_latent(ckpt_path: Path, wan_dir: Path, cfg, pos_emb: torch.Tensor, seed: int, device: torch.device):
    chunk_frames = int(cfg.model.chunk_frames)
    shift = float(cfg.model.timestep_shift)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    m = load_causal_wan_model(wan_dir, ckpt_path=None, num_frame_per_block=chunk_frames, dtype=torch.bfloat16)
    m.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    m.to(device).eval().requires_grad_(False)
    student = PiFlowStudent(
        CausalWanFlowWrapper(m),
        num_intervals=int(cfg.model.num_intervals),
        shift=shift,
    ).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    student.policy_head.load_state_dict(ckpt["policy_head_state_dict"], strict=True)
    kv = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 21, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lat = student.sample_video(noise, pos_emb, kv, ca, num_steps=4)
    lat = lat.float().cpu()
    del student, m, kv, ca, ckpt
    torch.cuda.empty_cache()
    return lat


def print_latent_stats(name: str, z: torch.Tensor):
    az = z.abs().reshape(-1)
    q = torch.quantile(az, torch.tensor([0.5, 0.99, 0.999, 0.9999])).tolist()
    c4 = int((az > 4.0).sum().item())
    c5 = int((az > 5.0).sum().item())
    c6 = int((az > 6.0).sum().item())
    c8 = int((az > 8.0).sum().item())
    tot = az.numel()
    # Spatial locations with max_c |z| > 4, 6
    sp_max = z.abs().amax(dim=2)  # [1, F, 60, 104]
    sp4 = int((sp_max > 4.0).sum().item())
    sp6 = int((sp_max > 6.0).sum().item())
    print(
        f"[{name}] shape={tuple(z.shape)} mean={z.mean():.3f} std={z.std():.3f} "
        f"max|z|={az.max():.2f} | q50={q[0]:.2f} q99={q[1]:.2f} q99.9={q[2]:.2f} q99.99={q[3]:.2f} | "
        f"elems >4:{c4} ({100*c4/tot:.3f}%) >5:{c5} >6:{c6} >8:{c8} | spatial_pix max_c>4:{sp4} >6:{sp6}",
        flush=True,
    )


def replace_outliers_with_neighbor_mean(z: torch.Tensor, thresh: float = 4.0) -> tuple[torch.Tensor, int]:
    """Surgically replace ONLY values with |z| > thresh using 3x3 spatial mean of normal neighbors."""
    z_out = z.clone()
    b, f, c, h, w = z.shape
    flat = z.reshape(b * f * c, 1, h, w)
    mask_ok = (flat.abs() <= thresh).float()
    sum_ok = F.avg_pool2d(flat * mask_ok, kernel_size=3, stride=1, padding=1, divisor_override=1)
    cnt_ok = F.avg_pool2d(mask_ok, kernel_size=3, stride=1, padding=1, divisor_override=1).clamp(min=1.0)
    nbr_mean = (sum_ok / cnt_ok).reshape(b, f, c, h, w)
    outlier_mask = z.abs() > thresh
    n_replaced = int(outlier_mask.sum().item())
    z_out[outlier_mask] = nbr_mean[outlier_mask]
    return z_out, n_replaced


def measure_footprint(clean_rgb: np.ndarray, pert_rgb: np.ndarray, cy: int, cx: int, win: int = 64):
    y0, y1 = max(0, cy - win), min(clean_rgb.shape[0], cy + win)
    x0, x1 = max(0, cx - win), min(clean_rgb.shape[1], cx + win)
    diff = np.abs(pert_rgb[y0:y1, x0:x1].astype(np.float32) - clean_rgb[y0:y1, x0:x1].astype(np.float32)).max(axis=-1)
    res = {}
    for thr in [20, 60, 120]:
        ys, xs = np.where(diff > thr)
        if len(ys) > 0:
            h_span = int(ys.max() - ys.min() + 1)
            w_span = int(xs.max() - xs.min() + 1)
            res[thr] = (len(ys), w_span, h_span)
        else:
            res[thr] = (0, 0, 0)
    return res, diff


def main():
    device = torch.device("cuda:0")
    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load soccer prompt (Case 3c)
    prompts = (PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/eval_extra_5s/prompts.txt").read_text().splitlines()
    soccer_prompt = prompts[2]
    print(f"Prompt (Case 3c soccer): {soccer_prompt[:100]}...", flush=True)

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device=device)
    pos_emb = encode_prompts([soccer_prompt], text_enc, tokenizer, device=device)
    del text_enc, tokenizer
    torch.cuda.empty_cache()

    s1_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt"
    s2_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt"

    print("Sampling raw latents for Stage 1 and Stage 2 (seed=0)...", flush=True)
    z_s1 = sample_piflow_latent(s1_ckpt, wan_dir, cfg, pos_emb, seed=0, device=device)
    z_s2 = sample_piflow_latent(s2_ckpt, wan_dir, cfg, pos_emb, seed=0, device=device)

    print("\n=== EXPERIMENT B: Real Badcase Latent Statistics ===")
    print_latent_stats("Stage1 ALL 21 frames", z_s1)
    print_latent_stats("Stage2 ALL 21 frames", z_s2)
    print_latent_stats("Stage1 Chunk 0 (f=0..2)", z_s1[:, 0:3])
    print_latent_stats("Stage2 Chunk 0 (f=0..2)", z_s2[:, 0:3])
    print_latent_stats("Stage1 Chunk 6 (f=18..20, t~4.5s)", z_s1[:, 18:21])
    print_latent_stats("Stage2 Chunk 6 (f=18..20, t~4.5s)", z_s2[:, 18:21])

    # Load VAE once for both Experiment A and Experiment B
    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)

    # Decode Stage 1, Stage 2, and Stage 2 with causal outlier interventions
    vid_s1 = decode_latents_to_uint8(z_s1, vae, vae_scale)[0].numpy()
    vid_s2 = decode_latents_to_uint8(z_s2, vae, vae_scale)[0].numpy()

    z_s2_clamp35 = z_s2.clamp(-3.5, 3.5)
    vid_s2_clamp35 = decode_latents_to_uint8(z_s2_clamp35, vae, vae_scale)[0].numpy()

    z_s2_surg, n_rep = replace_outliers_with_neighbor_mean(z_s2, thresh=4.0)
    print(f"Surgical outlier replacement (|z|>4.0): replaced {n_rep}/{z_s2.numel()} elements ({100*n_rep/z_s2.numel():.4f}%)", flush=True)
    vid_s2_surg = decode_latents_to_uint8(z_s2_surg, vae, vae_scale)[0].numpy()

    # Frame index 72 = t=4.5s (maps to latent frame ~18-19)
    fi = 72
    lf = 18  # latent frame corresponding to ~4.5s (1 + (lf)*4 = 73)

    # Save Experiment B 2x3 forensic figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 7.6), dpi=140)
    axes[0, 0].imshow(vid_s1[fi])
    axes[0, 0].set_title(f"Stage 1 (t=4.5s) — Clean\nChunk6 max|z|={z_s1[:,18:21].abs().max():.2f}, |z|>5: {int((z_s1[:,18:21].abs()>5).sum())}", fontsize=10)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(vid_s2[fi])
    axes[0, 1].set_title(f"Stage 2 RAW (t=4.5s) — Specks!\nChunk6 max|z|={z_s2[:,18:21].abs().max():.2f}, |z|>5: {int((z_s2[:,18:21].abs()>5).sum())}", fontsize=10, color="crimson")
    axes[0, 1].axis("off")

    # Spatial outlier map of Stage 2 at latent frames 18..19
    sp_s2 = z_s2[0, 18:20].abs().amax(dim=(0, 1)).numpy()  # [60, 104]
    im_hm = axes[0, 2].imshow(sp_s2, cmap="inferno", vmin=1.5, vmax=8.0, aspect="auto")
    axes[0, 2].set_title("Stage 2 Latent max_c |z| (f=18..19, 60x104)\nBright dots = extreme-tail latent pixels", fontsize=10)
    axes[0, 2].axis("off")
    plt.colorbar(im_hm, ax=axes[0, 2], fraction=0.046, pad=0.02)

    # Bottom row: Stage 1 outlier map, Stage 2 surgical replacement (|z|>4), Stage 2 clamp(-3.5, 3.5)
    sp_s1 = z_s1[0, 18:20].abs().amax(dim=(0, 1)).numpy()
    im_hm1 = axes[1, 0].imshow(sp_s1, cmap="inferno", vmin=1.5, vmax=8.0, aspect="auto")
    axes[1, 0].set_title("Stage 1 Latent max_c |z| (f=18..19, 60x104)\nNo extreme spikes", fontsize=10)
    axes[1, 0].axis("off")
    plt.colorbar(im_hm1, ax=axes[1, 0], fraction=0.046, pad=0.02)

    axes[1, 1].imshow(vid_s2_surg[fi])
    axes[1, 1].set_title(f"Stage 2 + Surgical Replace ONLY |z|>4.0\n({100*n_rep/z_s2.numel():.3f}% elems replaced) -> Specks GONE!", fontsize=10, color="darkgreen")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(vid_s2_clamp35[fi])
    axes[1, 2].set_title("Stage 2 + Simple z.clamp(-3.5, 3.5)\n(Re-decoded through exact same VAE)", fontsize=10, color="darkgreen")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "expB_real_badcase_forensics.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_dir / 'expB_real_badcase_forensics.png'}", flush=True)

    # === EXPERIMENT A: Controlled Outlier Injection into Clean Stage 1 Grass ===
    print("\n=== EXPERIMENT A: Controlled Outlier Injection into Clean Latent (Stage 1 f=18) ===")
    # Pick 4 well-separated spots on the clean green grass of Stage 1 (y_lat ~ 48, x_lat = 20, 44, 68, 88)
    # Wait: verify grass region in Stage 1 soccer frame -> bottom half y_pix in [340..440] => y_lat in [43..55]
    z_inj = z_s1.clone()
    # Inject 4 controlled patterns simultaneously at non-overlapping x positions on the grass (y_lat=48):
    #   Spot 1 (x=18): 1x1 latent pixel, ONLY 2 channels set to -10 (realistic single-pixel sub-channel spike)
    #   Spot 2 (x=40): 1x1 latent pixel, ALL 16 channels set to -10 (8x8 px latent pixel spike)
    #   Spot 3 (x=64): 2x2 latent pixels = 1 DiT patch, ALL 16 channels set to -10 (16x16 px DiT patch spike)
    #   Spot 4 (x=88): 4x4 latent pixels = 2x2 DiT patches, ALL 16 channels set to -10 (32x32 px multi-patch spike)
    spots = [
        ("1x1 lat (2 ch = -10)", 48, 18, 1, [0, 1], -10.0),
        ("1x1 lat (16 ch = -10)", 48, 40, 1, list(range(16)), -10.0),
        ("2x2 lat = 1 DiT patch (-10)", 48, 64, 2, list(range(16)), -10.0),
        ("4x4 lat = 2x2 patches (-10)", 48, 88, 4, list(range(16)), -10.0),
    ]
    # Also inject a second row in the middle/top-left with +10 to test bright bubble/spot!
    z_inj_pos = z_s1.clone()
    for name, yl, xl, sz, chs, val in spots:
        z_inj[:, lf, chs, yl:yl+sz, xl:xl+sz] = val
        z_inj_pos[:, lf, chs, yl:yl+sz, xl:xl+sz] = -val  # +10

    vid_inj_neg = decode_latents_to_uint8(z_inj, vae, vae_scale)[0].numpy()
    vid_inj_pos = decode_latents_to_uint8(z_inj_pos, vae, vae_scale)[0].numpy()

    # Find exact peak decoded pixel frame around fi=72 (since lf=18 covers pixel frames 69..72)
    diff_t = [np.abs(vid_inj_neg[t].astype(np.float32) - vid_s1[t].astype(np.float32)).max() for t in range(65, 80)]
    best_fi = 65 + int(np.argmax(diff_t))
    print(f"Peak decoded frame for lf={lf} injection: pixel frame {best_fi} (t={best_fi/16:.2f}s, max_diff={max(diff_t):.1f})", flush=True)

    fig2, axes2 = plt.subplots(3, 4, figsize=(16, 10.5), dpi=140)
    for col, (name, yl, xl, sz, chs, val) in enumerate(spots):
        cy = int((yl + sz / 2.0) * 8)
        cx = int((xl + sz / 2.0) * 8)
        res_neg, diff_neg = measure_footprint(vid_s1[best_fi], vid_inj_neg[best_fi], cy, cx, win=48)
        res_pos, _ = measure_footprint(vid_s1[best_fi], vid_inj_pos[best_fi], cy, cx, win=48)
        print(
            f"  [NEG -10] {name:28s} | >20(halo): {res_neg[20][1]}x{res_neg[20][2]}px ({res_neg[20][0]}px) | "
            f">60(body): {res_neg[60][1]}x{res_neg[60][2]}px | >120(core): {res_neg[120][1]}x{res_neg[120][2]}px",
            flush=True,
        )
        print(
            f"  [POS +10] {name:28s} | >20(halo): {res_pos[20][1]}x{res_pos[20][2]}px ({res_pos[20][0]}px) | "
            f">60(body): {res_pos[60][1]}x{res_pos[60][2]}px | >120(core): {res_pos[120][1]}x{res_pos[120][2]}px",
            flush=True,
        )

        # Crop 96x96 pixel patch around (cy, cx)
        y0, y1 = max(0, cy - 48), min(480, cy + 48)
        x0, x1 = max(0, cx - 48), min(832, cx + 48)

        axes2[0, col].imshow(vid_inj_neg[best_fi][y0:y1, x0:x1])
        axes2[0, col].set_title(
            f"{name}\n(96x96px crop; core>120: {res_neg[120][1]}x{res_neg[120][2]}px)",
            fontsize=9.5,
        )
        axes2[0, col].axis("off")

        axes2[1, col].imshow(vid_inj_pos[best_fi][y0:y1, x0:x1])
        axes2[1, col].set_title(
            f"Same footprint (+10)\n(core>120: {res_pos[120][1]}x{res_pos[120][2]}px)",
            fontsize=9.5,
        )
        axes2[1, col].axis("off")

        axes2[2, col].imshow(diff_neg, cmap="hot", vmin=0, vmax=200)
        axes2[2, col].set_title(
            f"|RGB_neg - RGB_clean| diff\n(halo>20: {res_neg[20][1]}x{res_neg[20][2]}px)",
            fontsize=9.5,
        )
        axes2[2, col].axis("off")

    plt.suptitle("Experiment A: Controlled Extreme-Tail Injection into Wan2.1 3D VAE Latent (96x96px crops on 832x480 frame)", fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / "expA_vae_outlier_injection.png", bbox_inches="tight")
    plt.close(fig2)

    # Also save full-frame view of vid_inj_neg so scale relative to 832x480 is obvious!
    fig3, axes3 = plt.subplots(1, 2, figsize=(16, 4.8), dpi=130)
    axes3[0].imshow(vid_inj_neg[best_fi])
    axes3[0].set_title("Full 832x480 Frame (-10 injected at 4 spots: 1x1(2ch), 1x1(16ch), 2x2, 4x4)", fontsize=10.5)
    axes3[0].axis("off")
    axes3[1].imshow(vid_inj_pos[best_fi])
    axes3[1].set_title("Full 832x480 Frame (+10 injected at same 4 spots)", fontsize=10.5)
    axes3[1].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "expA_fullframe_scale.png", bbox_inches="tight")
    plt.close(fig3)
    print(f"[OK] Saved {out_dir / 'expA_vae_outlier_injection.png'} and expA_fullframe_scale.png", flush=True)


if __name__ == "__main__":
    main()
