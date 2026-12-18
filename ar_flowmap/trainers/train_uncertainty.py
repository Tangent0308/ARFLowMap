"""Stage 0: Train Uncertainty Head (500 updates, bs=8) + 64-bin (mu, sigma) calibration + Fig. 4/5/10 diagnostics.

Launch on 8xH100:
    torchrun --nproc_per_node=8 -m ar_flowmap.trainers.train_uncertainty --config configs/p0_causal_forcing_piflow.yaml
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_flowmap.guidance.guided_teacher import GuidedARTeacher
from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
)
from ar_flowmap.models.uncertainty_head import (
    UncertaintyHead,
    UncertaintyNormalizer,
    compute_patch_mse_residual,
    smooth_uncertainty_3x3,
    uncertainty_nll_loss,
)
from ar_flowmap.utils.data import (
    WanTarShardDataset,
    decode_latents_to_uint8,
    get_or_create_negative_embed,
    load_wan_vae,
)
from ar_flowmap.utils.sdpa_patch import make_shifted_grid, warp_t


def setup_dist():
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda")
    return rank, local_rank, world_size, device


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


@torch.no_grad()
def calibrate_normalizer_64bins(
    teacher: CausalWanFlowWrapper,
    head: UncertaintyHead,
    dataset: WanTarShardDataset,
    skip_block_idx: int,
    num_chunks: int,
    chunk_frames: int,
    num_bins: int,
    shift: float,
    calib_videos: int,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[UncertaintyNormalizer, float]:
    """Precompute (mu, sigma) of 3x3-smoothed u_tilde at 64 noise levels for each of the 7 chunks."""
    head.eval()
    # 64 noise levels spanning shifted trajectory (avoiding exact 0 where residual is undefined)
    u_grid = torch.linspace(0.01, 1.0, num_bins, device=device, dtype=torch.float32)
    noise_grid = warp_t(u_grid, shift=shift)

    n_total = min(calib_videos, len(dataset))
    my_indices = list(range(rank, n_total, world_size))

    sum_val = torch.zeros((num_chunks, num_bins), device=device, dtype=torch.float64)
    sum_sq = torch.zeros((num_chunks, num_bins), device=device, dtype=torch.float64)
    count = torch.zeros((num_chunks, num_bins), device=device, dtype=torch.float64)

    if rank == 0:
        print(f"[Calib] Computing 64-bin stats across {n_total} videos ({len(my_indices)}/rank)...", flush=True)

    # Evaluate each video at all 64 noise bins (fast packed TF: ~64 * 0.08s = ~5s per video -> ~160s/rank on 8 GPUs)
    # To make calibration extra fast (<45s), evaluate 8 bins per video on 256 videos -> 32 videos per bin x 3 frames x 1560 patches = 149,760 patches per (chunk, bin)!
    bins_per_video = 8 if n_total >= 64 else num_bins
    rng = torch.Generator(device=device).manual_seed(1234 + rank)

    for v_i, idx in enumerate(my_indices):
        sample = dataset[idx]
        clean_vid = sample["latent"].unsqueeze(0).to(device=device, dtype=torch.float32)
        pos_emb = sample["prompt_embeds"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)

        if bins_per_video == num_bins:
            bin_list = list(range(num_bins))
        else:
            # Deterministic round-robin coverage so every bin gets equal videos!
            start_b = (idx * bins_per_video) % num_bins
            bin_list = [(start_b + k) % num_bins for k in range(bins_per_video)]

        for b_idx in bin_list:
            sig = noise_grid[b_idx]
            eps = torch.randn(clean_vid.shape, generator=rng, device=device, dtype=torch.float32)
            noisy_vid = (1.0 - sig) * clean_vid + sig * eps
            sigma_bf = sig.expand(1, clean_vid.shape[1])

            _, block_feat = teacher.forward_teacher_forcing_packed(
                noisy_vid, clean_vid, sigma_bf, pos_emb, return_block_idx=skip_block_idx
            )
            u_hat = head(block_feat, num_frames=clean_vid.shape[1], sigma=sigma_bf)  # [1, 21, 1560]
            u_tilde = smooth_uncertainty_3x3(u_hat)  # [1, 21, 1560]

            for c in range(num_chunks):
                vals = u_tilde[0, c * chunk_frames : (c + 1) * chunk_frames].double()
                sum_val[c, b_idx] += vals.sum()
                sum_sq[c, b_idx] += vals.pow(2).sum()
                count[c, b_idx] += vals.numel()

    if dist.is_initialized():
        dist.all_reduce(sum_val, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_sq, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)

    mu = (sum_val / count.clamp(min=1.0)).float()
    var = (sum_sq / count.clamp(min=1.0) - mu.double().pow(2)).clamp(min=1e-8)
    std = var.sqrt().float()

    normalizer = UncertaintyNormalizer(
        num_chunks=num_chunks,
        num_noise_levels=num_bins,
        u_bar=0.5,
        sigma_u=0.5,
    ).to(device)
    normalizer.noise_grid.copy_(noise_grid)
    normalizer.mu.copy_(mu)
    normalizer.std.copy_(std)

    # Sanity check: compute empirical post-clipping mean of u_p (paper Appendix C.3 reports ~0.61)
    u_sum = torch.zeros(1, device=device, dtype=torch.float64)
    u_cnt = torch.zeros(1, device=device, dtype=torch.float64)
    check_indices = my_indices[: max(1, min(8, len(my_indices)))]
    chunk_ids_21 = torch.arange(num_chunks, device=device).repeat_interleave(chunk_frames)

    for idx in check_indices:
        sample = dataset[idx]
        clean_vid = sample["latent"].unsqueeze(0).to(device=device, dtype=torch.float32)
        pos_emb = sample["prompt_embeds"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        u_c = torch.empty((1, num_chunks), device=device).uniform_(0.05, 0.95)
        sig_bf = warp_t(u_c, shift=shift).repeat_interleave(chunk_frames, dim=1)
        eps = torch.randn_like(clean_vid)
        sig_5d = sig_bf.view(1, clean_vid.shape[1], 1, 1, 1)
        noisy_vid = (1.0 - sig_5d) * clean_vid + sig_5d * eps
        _, block_feat = teacher.forward_teacher_forcing_packed(
            noisy_vid, clean_vid, sig_bf, pos_emb, return_block_idx=skip_block_idx
        )
        u_hat = head(block_feat, num_frames=clean_vid.shape[1], sigma=sig_bf)
        u_p = normalizer.compute_skip_weights(u_hat, chunk_ids_21, sig_bf)
        u_sum += u_p.double().sum()
        u_cnt += u_p.numel()

    if dist.is_initialized():
        dist.all_reduce(u_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(u_cnt, op=dist.ReduceOp.SUM)
    mean_u = (u_sum / u_cnt.clamp(min=1.0)).item()
    return normalizer, mean_u


@torch.no_grad()
def run_phase1_diagnostics(
    teacher: CausalWanFlowWrapper,
    head: UncertaintyHead,
    normalizer: UncertaintyNormalizer,
    dataset: WanTarShardDataset,
    neg_embed: torch.Tensor,
    wan_base_dir: Path,
    skip_block_idx: int,
    shift: float,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    """Run rank-0 Figure 5 heatmap visualization & Figure 4 / Figure 10 Lipschitz ratio diagnostic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    head.eval()
    neg_emb = neg_embed.to(device=device, dtype=torch.bfloat16)

    # --- A. Figure 5: Uncertainty heatmap overlaid on video frames ---
    vae, vae_scale = load_wan_vae(wan_base_dir, device=device, dtype=torch.bfloat16)
    sample0 = dataset[0]
    clean_vid = sample0["latent"].unsqueeze(0).to(device=device, dtype=torch.float32)
    pos_emb = sample0["prompt_embeds"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    sig_eval = torch.full((1, 21), 0.7, device=device, dtype=torch.float32)
    torch.manual_seed(0)
    noisy_vid = 0.3 * clean_vid + 0.7 * torch.randn_like(clean_vid)
    _, feat = teacher.forward_teacher_forcing_packed(
        noisy_vid, clean_vid, sig_eval, pos_emb, return_block_idx=skip_block_idx
    )
    u_hat = head(feat, num_frames=21, sigma=sig_eval)
    chunk_ids = torch.arange(7, device=device).repeat_interleave(3)
    u_p = normalizer.compute_skip_weights(u_hat, chunk_ids, sig_eval).view(21, 30, 52).cpu().numpy()

    vid_rgb = decode_latents_to_uint8(clean_vid, vae, vae_scale)[0].numpy()  # [81, 480, 832, 3]
    del vae
    torch.cuda.empty_cache()

    fig, axes = plt.subplots(2, 4, figsize=(16, 5.2))
    lat_frames = [3, 9, 15, 20]  # chunks 1, 3, 5, 6
    for col, lf in enumerate(lat_frames):
        pf = min(len(vid_rgb) - 1, lf * 4)
        axes[0, col].imshow(vid_rgb[pf])
        axes[0, col].set_title(f"Frame {pf} (chunk {lf // 3})")
        axes[0, col].axis("off")

        up_img = np.array(
            Image.fromarray(u_p[lf]).resize((832, 480), resample=Image.BILINEAR)
        )
        axes[1, col].imshow(vid_rgb[pf], alpha=0.35)
        im = axes[1, col].imshow(up_img, cmap="Reds", alpha=0.75, vmin=0.0, vmax=max(1.5, float(np.percentile(u_p, 98))))
        axes[1, col].set_title(f"u_p mean={u_p[lf].mean():.2f}, max={u_p[lf].max():.2f}")
        axes[1, col].axis("off")
    plt.tight_layout()
    fig5_path = out_dir / f"fig5_uncertainty_block{skip_block_idx}.png"
    plt.savefig(fig5_path, dpi=140)
    plt.close(fig)

    # --- B. Figure 4 & Figure 10: Normalized Lipschitz ratio C_v(lambda) on Chunk 0 & Chunk 1 ---
    kv_pos = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca_pos = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
    kv_neg = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca_neg = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    gt_ma = GuidedARTeacher(
        teacher, head, normalizer, skip_block_idx=skip_block_idx, guidance_mode="motion_aware", w_scale=5.0
    )
    gt_cfg = GuidedARTeacher(
        teacher, skip_block_idx=skip_block_idx, guidance_mode="cfg", w_scale=5.0
    )

    lambdas = [0.0, 0.5, 1.0, 1.5, 2.0]
    cv_records: Dict[str, Dict[int, List[float]]] = {
        "motion_aware": {0: [0.0] * len(lambdas), 1: [0.0] * len(lambdas)},
        "skip_layer": {0: [0.0] * len(lambdas), 1: [0.0] * len(lambdas)},
        "cfg": {0: [0.0] * len(lambdas), 1: [0.0] * len(lambdas)},
    }
    n_diag_videos = min(8, len(dataset))
    diag_sigmas = [0.5, 0.7, 0.85]
    eps_pert = 0.02
    n_pairs = 0

    for v_i in range(n_diag_videos):
        s = dataset[v_i]
        cv = s["latent"].unsqueeze(0).to(device=device, dtype=torch.float32)
        pe = s["prompt_embeds"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        teacher.cache_clean_video_prefix(cv, pe, kv_pos, ca_pos, num_chunks_to_cache=1)
        teacher.cache_clean_video_prefix(cv, neg_emb, kv_neg, ca_neg, num_chunks_to_cache=1)

        for chunk_idx in (0, 1):
            f0 = chunk_idx * 3
            x0_c = cv[:, f0 : f0 + 3]
            for sig_val in diag_sigmas:
                gen = torch.Generator(device=device).manual_seed(1000 + v_i * 31 + chunk_idx * 7 + int(sig_val * 100))
                noise = torch.randn(x0_c.shape, generator=gen, device=device)
                xa = (1.0 - sig_val) * x0_c + sig_val * noise
                delta = torch.randn(x0_c.shape, generator=gen, device=device)
                delta = delta / (delta.pow(2).mean().sqrt() + 1e-8) * (eps_pert * xa.pow(2).mean().sqrt())
                xb = xa + delta
                sig_t = torch.tensor([sig_val], device=device)
                x_pair_rms = torch.sqrt(0.5 * (xa.pow(2).mean() + xb.pow(2).mean()))
                dx_rms = (xa - xb).pow(2).mean().sqrt()

                # Evaluate motion_aware, uniform skip_layer (using mean u_p of state!), and CFG
                out_ma_a = gt_ma.predict_guided_chunk(xa, sig_t, chunk_idx, pe, neg_emb, kv_pos, ca_pos, kv_neg, ca_neg, return_components=True)
                out_ma_b = gt_ma.predict_guided_chunk(xb, sig_t, chunk_idx, pe, neg_emb, kv_pos, ca_pos, kv_neg, ca_neg, return_components=True)
                mean_u_state = float(0.5 * (out_ma_a["skip_u"].mean().item() + out_ma_b["skip_u"].mean().item()))

                gt_slg = GuidedARTeacher(
                    teacher, skip_block_idx=skip_block_idx, guidance_mode="skip_layer", fixed_skip_weight=mean_u_state, w_scale=5.0
                )
                out_slg_a = gt_slg.predict_guided_chunk(xa, sig_t, chunk_idx, pe, neg_emb, kv_pos, ca_pos, kv_neg, ca_neg, return_components=True)
                out_slg_b = gt_slg.predict_guided_chunk(xb, sig_t, chunk_idx, pe, neg_emb, kv_pos, ca_pos, kv_neg, ca_neg, return_components=True)
                out_cfg_a = gt_cfg.predict_guided_chunk(xa, sig_t, chunk_idx, pe, neg_emb, kv_pos, ca_pos, kv_neg, ca_neg, return_components=True)
                out_cfg_b = gt_cfg.predict_guided_chunk(xb, sig_t, chunk_idx, pe, neg_emb, kv_pos, ca_pos, kv_neg, ca_neg, return_components=True)

                for name, oa, ob in (
                    ("motion_aware", out_ma_a, out_ma_b),
                    ("skip_layer", out_slg_a, out_slg_b),
                    ("cfg", out_cfg_a, out_cfg_b),
                ):
                    ga = oa["v_pos"] - oa["v_neg"]
                    gb = ob["v_pos"] - ob["v_neg"]
                    ga_hat = ga / (ga.pow(2).mean().sqrt() + 1e-8)
                    gb_hat = gb / (gb.pow(2).mean().sqrt() + 1e-8)
                    for li, lam in enumerate(lambdas):
                        va = oa["v_pos"] + lam * ga_hat
                        vb = ob["v_pos"] + lam * gb_hat
                        v_rms = torch.sqrt(0.5 * (va.pow(2).mean() + vb.pow(2).mean()))
                        dv_rms = (va - vb).pow(2).mean().sqrt()
                        cv_val = ((dv_rms / (v_rms + 1e-8)) / (dx_rms / (x_pair_rms + 1e-8))).item()
                        cv_records[name][chunk_idx][li] += cv_val
        n_pairs += len(diag_sigmas)

    summary = {"block_idx": skip_block_idx, "fig5_path": str(fig5_path), "cv_pct_change": {}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for chunk_idx, title in ((0, "(a) First chunk"), (1, "(b) Second chunk")):
        summary["cv_pct_change"][chunk_idx] = {}
        for name, style in (("motion_aware", "-o"), ("skip_layer", "--s"), ("cfg", ":^")):
            vals = [v / n_pairs for v in cv_records[name][chunk_idx]]
            base = vals[0]
            pct = [100.0 * (v / base - 1.0) for v in vals]
            summary["cv_pct_change"][chunk_idx][name] = pct
            axes[chunk_idx].plot(lambdas, pct, style, label=name)
        axes[chunk_idx].axhline(0.0, color="gray", linewidth=0.8)
        axes[chunk_idx].set_xlabel("Guidance norm lambda")
        axes[chunk_idx].set_ylabel("C_v Change (%)")
        axes[chunk_idx].set_title(f"{title} (block {skip_block_idx})")
        axes[chunk_idx].legend()
        axes[chunk_idx].grid(True, alpha=0.3)
    plt.tight_layout()
    fig4_path = out_dir / f"fig4_lipschitz_block{skip_block_idx}.png"
    plt.savefig(fig4_path, dpi=140)
    plt.close(fig)
    summary["fig4_path"] = str(fig4_path)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/p0_causal_forcing_piflow.yaml")
    parser.add_argument("--skip_block_idx", type=int, default=None, help="Override block index l (default from config)")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--calib_videos", type=int, default=None)
    parser.add_argument("--resume_head", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_dist()
    cfg = OmegaConf.load(str(resolve_path(args.config)))

    skip_block_idx = args.skip_block_idx if args.skip_block_idx is not None else int(cfg.model.skip_block_idx)
    total_steps = args.steps if args.steps is not None else int(cfg.uncertainty_head.steps)
    calib_videos = args.calib_videos if args.calib_videos is not None else int(cfg.uncertainty_head.calib_videos)
    global_bs = int(cfg.uncertainty_head.batch_size)
    assert global_bs % world_size == 0, f"batch_size={global_bs} must divide world_size={world_size}"
    micro_bs = global_bs // world_size

    out_dir = Path(args.output_dir) if args.output_dir else resolve_path(cfg.paths.output_root) / f"stage0_uncertainty_b{skip_block_idx}"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Stage 0: Uncertainty Head (block={skip_block_idx}, steps={total_steps}, bs={global_bs}) ===", flush=True)
    if dist.is_initialized():
        dist.barrier()

    wan_dir = resolve_path(cfg.paths.wan_base_dir)
    teacher_ckpt = resolve_path(cfg.paths.teacher_ckpt)
    neg_cache = resolve_path(cfg.paths.neg_embed_cache)
    shard_pat = str(resolve_path(cfg.paths.clean_shards_pattern))

    # Ensure negative prompt embedding is cached on rank 0 before launching
    if rank == 0:
        get_or_create_negative_embed(neg_cache, wan_dir, device=device)
    if dist.is_initialized():
        dist.barrier()
    neg_embed = torch.load(str(neg_cache), map_location="cpu", weights_only=True)

    # Load frozen AR teacher
    teacher_model = load_causal_wan_model(
        wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=int(cfg.model.chunk_frames), dtype=torch.bfloat16
    )
    teacher_model.to(device).eval().requires_grad_(False)
    teacher = CausalWanFlowWrapper(teacher_model)

    # Initialize UncertaintyHead (FP32 master params)
    head = UncertaintyHead(dim=1536, num_heads=12, ffn_ratio=4.0, use_time_cond=True).to(device=device, dtype=torch.float32)
    if args.resume_head:
        r_ckpt = torch.load(args.resume_head, map_location="cpu", weights_only=True)
        head.load_state_dict(r_ckpt["head_state_dict"] if "head_state_dict" in r_ckpt else r_ckpt)
        if rank == 0:
            print(f"[Stage0] Resumed head weights from {args.resume_head}", flush=True)
    if dist.is_initialized():
        head_ddp = DDP(head, device_ids=[local_rank], output_device=local_rank)
    else:
        head_ddp = head

    optimizer = torch.optim.AdamW(
        head_ddp.parameters(),
        lr=float(cfg.uncertainty_head.lr),
        weight_decay=float(cfg.uncertainty_head.weight_decay),
    )
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-5)

    dataset = WanTarShardDataset(shard_pat, return_prompt=False)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True) if dist.is_initialized() else None
    loader = DataLoader(
        dataset,
        batch_size=micro_bs,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    shift = float(cfg.model.timestep_shift)
    num_chunks = int(cfg.model.num_chunks)
    chunk_frames = int(cfg.model.chunk_frames)

    t0 = time.time()
    step = 0
    epoch = 0
    head_ddp.train()

    while step < total_steps and not args.resume_head:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            if step >= total_steps:
                break
            clean_vid = batch["latent"].to(device=device, dtype=torch.float32)
            pos_emb = batch["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
            b, f = clean_vid.shape[:2]

            u_c = torch.empty((b, num_chunks), device=device, dtype=torch.float32).uniform_(0.01, 0.99)
            sig_bf = warp_t(u_c, shift=shift).repeat_interleave(chunk_frames, dim=1)
            eps = torch.randn_like(clean_vid)
            sig_5d = sig_bf.view(b, f, 1, 1, 1)
            noisy_vid = (1.0 - sig_5d) * clean_vid + sig_5d * eps
            target_v = eps - clean_vid

            with torch.no_grad():
                v_pred, block_feat = teacher.forward_teacher_forcing_packed(
                    noisy_vid, clean_vid, sig_bf, pos_emb, return_block_idx=skip_block_idx
                )
                e_p = compute_patch_mse_residual(v_pred, target_v)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_hat = head_ddp(block_feat, num_frames=f, sigma=sig_bf)
            loss = uncertainty_nll_loss(u_hat, e_p)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head_ddp.parameters(), 1.0)
            optimizer.step()
            lr_sched.step()

            step += 1
            if rank == 0 and (step == 1 or step % 50 == 0 or step == total_steps):
                with torch.no_grad():
                    corr = torch.corrcoef(torch.stack([u_hat.flatten(), (e_p + 1e-6).log().flatten()]))[0, 1].item()
                print(
                    f"[Stage0 step {step:4d}/{total_steps}] nll={loss.item():.4f} "
                    f"log_corr={corr:.4f} grad={float(grad_norm):.3f} lr={lr_sched.get_last_lr()[0]:.1e} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    raw_head = head_ddp.module if hasattr(head_ddp, "module") else head_ddp
    if rank == 0:
        # Always persist raw trained head weights BEFORE calibration & diagnostics!
        torch.save({"head_state_dict": raw_head.state_dict(), "skip_block_idx": skip_block_idx}, str(out_dir / "uncertainty_head_raw.pt"))
        print(f"[Stage0] Saved raw head checkpoint to {out_dir / 'uncertainty_head_raw.pt'}", flush=True)
    if dist.is_initialized():
        dist.barrier()
    normalizer, mean_u = calibrate_normalizer_64bins(
        teacher=teacher,
        head=raw_head,
        dataset=dataset,
        skip_block_idx=skip_block_idx,
        num_chunks=num_chunks,
        chunk_frames=chunk_frames,
        num_bins=int(cfg.uncertainty_head.num_noise_bins),
        shift=shift,
        calib_videos=calib_videos,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    if rank == 0:
        ckpt_out = out_dir / "uncertainty_head.pt"
        torch.save(
            {
                "head_state_dict": raw_head.state_dict(),
                "normalizer_stats": normalizer.get_stats_dict(),
                "skip_block_idx": skip_block_idx,
                "empirical_mean_u": mean_u,
            },
            str(ckpt_out),
        )
        print(
            f"[Stage0] Saved {ckpt_out} | Empirical post-clip mean(u_p) = {mean_u:.4f} (paper ref: ~0.61)",
            flush=True,
        )
        diag = run_phase1_diagnostics(
            teacher=teacher,
            head=raw_head,
            normalizer=normalizer,
            dataset=dataset,
            neg_embed=neg_embed,
            wan_base_dir=wan_dir,
            skip_block_idx=skip_block_idx,
            shift=shift,
            out_dir=out_dir,
            device=device,
        )
        print(f"[Stage0 Diagnostics] block={skip_block_idx}", flush=True)
        for c_idx in (0, 1):
            print(f"  Chunk {c_idx} C_v % change across lambda=[0,0.5,1,1.5,2]:", flush=True)
            for name, pct in diag["cv_pct_change"][c_idx].items():
                print(f"    {name:14s}: {[round(x, 2) for x in pct]}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
