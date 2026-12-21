"""Stage 1: Teacher-Forcing pi-Flow Distillation (64 updates, bs=32 on Causal Forcing, K=128, M=8).

Launch on 8xH100:
    torchrun --nproc_per_node=8 -m ar_flowmap.trainers.stage1_piflow \
        --config configs/p0_causal_forcing_piflow.yaml \
        --uncertainty_ckpt outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import imageio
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
from ar_flowmap.losses.piflow_loss import compute_piflow_chunk_loss
from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
)
from ar_flowmap.models.piflow_policy import PiFlowStudent
from ar_flowmap.models.uncertainty_head import UncertaintyHead, UncertaintyNormalizer
from ar_flowmap.utils.data import (
    WanTarShardDataset,
    decode_latents_to_uint8,
    get_or_create_negative_embed,
    load_wan_vae,
)


def setup_dist():
    if "RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(minutes=30),
            device_id=device,
        )
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda")
    return rank, local_rank, world_size, device


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_contact_sheet(video_thwc: np.ndarray, out_png: Path, num_cols: int = 5) -> None:
    indices = np.linspace(0, len(video_thwc) - 1, num_cols, dtype=int)
    frames = [Image.fromarray(video_thwc[i]) for i in indices]
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * num_cols, h))
    for k, im in enumerate(frames):
        sheet.paste(im, (k * w, 0))
    sheet.save(out_png)


@torch.no_grad()
def render_preview_samples(
    student_mod: PiFlowStudent,
    preview_embeds: List[torch.Tensor],
    wan_dir: Path,
    out_dir: Path,
    tag: str,
    device: torch.device,
    num_steps: int = 4,
) -> None:
    """Generate 4-NFE preview MP4 + contact sheet on rank 0."""
    was_training = student_mod.training
    student_mod.eval()
    kv = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    latents_list = []
    for idx, pe in enumerate(preview_embeds):
        gen = torch.Generator(device=device).manual_seed(42 + idx)
        noise = torch.randn((1, 21, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lat = student_mod.sample_video(
                noise_video=noise,
                prompt_embeds=pe.to(device=device, dtype=torch.bfloat16),
                kv_cache=kv,
                crossattn_cache=ca,
                num_steps=num_steps,
            )
        latents_list.append(lat.cpu())
    del kv, ca
    torch.cuda.empty_cache()

    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)
    for idx, lat in enumerate(latents_list):
        vid = decode_latents_to_uint8(lat, vae, vae_scale)[0].numpy()
        imageio.mimsave(str(out_dir / f"preview_{tag}_s{idx}.mp4"), vid, fps=16)
        save_contact_sheet(vid, out_dir / f"preview_{tag}_s{idx}.png")
    del vae
    torch.cuda.empty_cache()
    if was_training:
        student_mod.train()


def build_tf_source_states(
    clean_chunk: torch.Tensor,
    taus: torch.Tensor,
    source_grid_indices: List[int],
) -> List[Tuple[int, torch.Tensor]]:
    """Construct M=8 clean-noised source states (b, (1-tau_b)*x0 + tau_b*eps) for Teacher-Forcing."""
    states: List[Tuple[int, torch.Tensor]] = []
    x0 = clean_chunk.float()
    for b_val in source_grid_indices:
        sig = taus[b_val].to(device=x0.device, dtype=torch.float32)
        eps = torch.randn_like(x0)
        x_b = (1.0 - sig) * x0 + sig * eps
        states.append((b_val, x_b))
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/p0_causal_forcing_piflow.yaml")
    parser.add_argument("--uncertainty_ckpt", type=str, default=None)
    parser.add_argument("--guidance_mode", type=str, default=None, choices=["motion_aware", "skip_layer", "cfg", "none"])
    parser.add_argument("--fixed_skip_weight", type=float, default=None)
    parser.add_argument("--w_scale", type=float, default=None)
    parser.add_argument("--skip_block_idx", type=int, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--global_batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_jump_intervals", type=int, default=None)
    parser.add_argument("--num_source_states", type=int, default=None)
    parser.add_argument("--source_sample_size", type=int, default=None, help="Optional random subset size sampled per chunk from num_source_states")
    parser.add_argument("--preview_nfe", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--init_from", type=str, default=None, help="Optional Stage 1 pi-Flow checkpoint to warm-start progressive jump curriculum")
    parser.add_argument("--no_preview", action="store_true")
    parser.add_argument("--target_eval_point", type=str, default=None, choices=["midpoint", "upper"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_dist()
    torch.manual_seed(args.seed + rank)
    py_rng = random.Random(args.seed + rank * 997)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = OmegaConf.load(str(resolve_path(args.config)))
    guidance_mode = args.guidance_mode or str(cfg.guidance.mode)
    fixed_skip_w = args.fixed_skip_weight if args.fixed_skip_weight is not None else float(cfg.guidance.fixed_skip_weight)
    w_scale = args.w_scale if args.w_scale is not None else float(cfg.guidance.w_scale)
    skip_block_idx = args.skip_block_idx if args.skip_block_idx is not None else int(cfg.model.skip_block_idx)
    total_updates = args.updates if args.updates is not None else int(cfg.stage1_tf.updates)
    target_eval_point = args.target_eval_point or str(cfg.stage1_tf.target_eval_point)
    save_every = args.save_every if args.save_every is not None else int(cfg.stage1_tf.save_every)
    lr = args.lr if args.lr is not None else float(cfg.stage1_tf.lr)
    preview_nfe = args.preview_nfe if args.preview_nfe is not None else int(cfg.model.infer_nfe)

    global_bs = args.global_batch_size if args.global_batch_size is not None else int(cfg.stage1_tf.global_batch_size)
    micro_bs = 1
    assert global_bs % (world_size * micro_bs) == 0, f"global_bs={global_bs} not divisible by world_size={world_size}"
    grad_accum = global_bs // (world_size * micro_bs)

    run_name = f"stage1_tf_{guidance_mode}"
    if guidance_mode == "skip_layer":
        run_name += f"_u{fixed_skip_w:.2f}"
    out_dir = Path(args.output_dir) if args.output_dir else resolve_path(cfg.paths.output_root) / run_name
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Stage 1 (TF pi-Flow): updates={total_updates}, global_bs={global_bs} "
            f"(world={world_size}, accum={grad_accum}), mode={guidance_mode}, w={w_scale}, "
            f"block={skip_block_idx}, eval_pt={target_eval_point} ===",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()

    wan_dir = resolve_path(cfg.paths.wan_base_dir)
    teacher_ckpt = resolve_path(cfg.paths.teacher_ckpt)
    neg_cache = resolve_path(cfg.paths.neg_embed_cache)
    shard_pat = str(resolve_path(cfg.paths.clean_shards_pattern))

    if rank == 0:
        get_or_create_negative_embed(neg_cache, wan_dir, device=device)
    if dist.is_initialized():
        dist.barrier()
    neg_embed = torch.load(str(neg_cache), map_location="cpu", weights_only=True).to(device=device, dtype=torch.bfloat16)

    # 1. Load frozen AR Teacher (bf16)
    chunk_frames = int(cfg.model.chunk_frames)
    num_chunks = int(cfg.model.num_chunks)
    num_intervals = int(cfg.model.num_intervals)
    shift = float(cfg.model.timestep_shift)
    max_jump = args.max_jump_intervals if args.max_jump_intervals is not None else int(cfg.model.max_jump_intervals)
    m_states = args.num_source_states if args.num_source_states is not None else int(cfg.model.num_source_states)
    source_sample_size = args.source_sample_size if args.source_sample_size is not None else int(getattr(cfg.model, "source_sample_size", m_states))
    state_micro_batch = int(cfg.stage1_tf.state_micro_batch)

    teacher_model = load_causal_wan_model(wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=chunk_frames, dtype=torch.bfloat16)
    teacher_model.to(device).eval().requires_grad_(False)
    teacher = CausalWanFlowWrapper(teacher_model)

    # 2. Load Uncertainty Head & Normalizer (if motion_aware)
    unc_head = None
    unc_norm = None
    if guidance_mode == "motion_aware":
        default_unc = getattr(cfg.paths, "uncertainty_ckpt", None)
        unc_path = Path(args.uncertainty_ckpt) if args.uncertainty_ckpt else (
            resolve_path(str(default_unc)) if default_unc else (
                resolve_path(cfg.paths.output_root) / f"stage0_uncertainty_b{skip_block_idx}" / "uncertainty_head.pt"
            )
        )
        unc_ckpt = torch.load(str(unc_path), map_location="cpu", weights_only=True)
        skip_block_idx = int(unc_ckpt.get("skip_block_idx", skip_block_idx))
        unc_head = UncertaintyHead(dim=1536, num_heads=12, ffn_ratio=4.0, use_time_cond=True)
        unc_head.load_state_dict(unc_ckpt["head_state_dict"])
        unc_head.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        unc_norm = UncertaintyNormalizer(
            num_chunks=num_chunks,
            num_noise_levels=len(unc_ckpt["normalizer_stats"]["noise_grid"]),
            u_bar=float(unc_ckpt["normalizer_stats"]["u_bar"]),
            sigma_u=float(unc_ckpt["normalizer_stats"]["sigma_u"]),
        ).to(device)
        unc_norm.load_stats(unc_ckpt["normalizer_stats"])
        if rank == 0:
            print(f"[Stage1] Loaded UncertaintyHead from {unc_path} (block={skip_block_idx})", flush=True)

    guided_teacher = GuidedARTeacher(
        teacher=teacher,
        uncertainty_head=unc_head,
        uncertainty_normalizer=unc_norm,
        skip_block_idx=skip_block_idx,
        guidance_mode=guidance_mode,
        fixed_skip_weight=fixed_skip_w,
        w_scale=w_scale,
        gamma_scale=float(cfg.guidance.gamma_stage1),  # 1.0 in Stage 1
    )

    # 3. Initialize PiFlowStudent (FP32 master weights for numerical stability; BF16 autocast in forward!)
    student_backbone_model = load_causal_wan_model(
        wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=chunk_frames, dtype=torch.float32
    )
    if bool(cfg.stage1_tf.gradient_checkpointing):
        student_backbone_model.enable_gradient_checkpointing()
        student_backbone_model.checkpoint_every = 1
    student_backbone_model.to(device).train()
    student = PiFlowStudent(
        CausalWanFlowWrapper(student_backbone_model),
        num_intervals=num_intervals,
        shift=shift,
    ).to(device=device, dtype=torch.float32)

    if args.init_from:
        init_ckpt = torch.load(str(resolve_path(args.init_from)), map_location="cpu", weights_only=True)
        student.backbone.model.load_state_dict(init_ckpt["backbone_state_dict"], strict=True)
        student.policy_head.load_state_dict(init_ckpt["policy_head_state_dict"], strict=True)
        del init_ckpt
        if rank == 0:
            print(f"[Stage1] Warm-started PiFlowStudent from {args.init_from}", flush=True)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    if rank == 0:
        n_params = sum(p.numel() for p in trainable_params) / 1e9
        print(f"[Stage1] PiFlowStudent trainable params: {n_params:.3f}B", flush=True)

    if dist.is_initialized():
        student_ddp = DDP(student, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        student_ddp = student

    optimizer = torch.optim.AdamW(
        [p for p in student_ddp.parameters() if p.requires_grad],
        lr=lr,
        betas=(float(cfg.stage1_tf.beta1), float(cfg.stage1_tf.beta2)),
        weight_decay=float(cfg.stage1_tf.weight_decay),
    )

    # 4. DataLoader over clean Wan2.1-14B tar shards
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

    # Grab 2 fixed preview prompt embeddings on rank 0
    preview_embeds = [dataset[0]["prompt_embeds"].unsqueeze(0), dataset[1]["prompt_embeds"].unsqueeze(0)] if (rank == 0 and not args.no_preview) else []

    # Pre-allocate reusable KV caches (only chunks 0..5 need caching: 18 * 1560 = 28080 tokens)
    hist_seq_len = (num_chunks - 1) * chunk_frames * 1560
    student_kv = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    student_ca = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)
    teacher_kv_pos = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    teacher_ca_pos = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)
    teacher_kv_neg = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16) if guidance_mode != "none" else None
    teacher_ca_neg = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16) if guidance_mode != "none" else None

    # Source grid indices (e.g. M=8 -> [128,112,...,16]; M=16 -> [128,120,...,8])
    assert num_intervals % m_states == 0, f"num_intervals={num_intervals} must be divisible by m_states={m_states}"
    stride = num_intervals // m_states
    source_grid_indices = [num_intervals - k * stride for k in range(m_states)]
    if rank == 0:
        print(
            f"[Stage1] M={m_states} source grid indices (sample={source_sample_size}/chunk): "
            f"{source_grid_indices}, max_jump={max_jump}, lr={lr:.2e}",
            flush=True,
        )

    # Infinite batch iterator
    def batch_iter():
        ep = 0
        while True:
            if sampler is not None:
                sampler.set_epoch(ep)
            ep += 1
            for b in loader:
                yield b

    it = batch_iter()
    log_history = []
    t_start = time.time()

    for update_idx in range(1, total_updates + 1):
        t_step = time.time()
        optimizer.zero_grad(set_to_none=True)
        student_ddp.train()
        raw_student = student_ddp.module if hasattr(student_ddp, "module") else student_ddp

        step_loss = 0.0
        step_skip_u = 0.0
        step_skip_cnt = 0

        for ga in range(grad_accum):
            batch = next(it)
            clean_vid = batch["latent"].to(device=device, dtype=torch.float32)  # [1, 21, 16, 60, 104]
            pos_emb = batch["prompt_embeds"].to(device=device, dtype=torch.bfloat16)

            # Populate clean history KV caches for chunks 0..5 once per video!
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_student.backbone.cache_clean_video_prefix(
                    clean_vid, pos_emb, student_kv, student_ca, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                )
                teacher.cache_clean_video_prefix(
                    clean_vid, pos_emb, teacher_kv_pos, teacher_ca_pos, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                )
                if teacher_kv_neg is not None:
                    teacher.cache_clean_video_prefix(
                        clean_vid, neg_embed, teacher_kv_neg, teacher_ca_neg, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                    )

            backward_scale = 1.0 / (grad_accum * num_chunks)
            for c in range(num_chunks):
                f0 = c * chunk_frames
                clean_chunk = clean_vid[:, f0 : f0 + chunk_frames]
                if source_sample_size < len(source_grid_indices):
                    chunk_src_indices = sorted(py_rng.sample(source_grid_indices, source_sample_size), reverse=True)
                else:
                    chunk_src_indices = source_grid_indices
                src_states = build_tf_source_states(clean_chunk, raw_student.taus, chunk_src_indices)
                is_very_last = (ga == grad_accum - 1) and (c == num_chunks - 1)

                m = compute_piflow_chunk_loss(
                    student=student_ddp,
                    guided_teacher=guided_teacher,
                    chunk_idx=c,
                    source_states=src_states,
                    pos_embeds=pos_emb,
                    neg_embeds=neg_embed,
                    student_kv=student_kv,
                    student_ca=None,  # Keep None during training so text_embedding & cross_attn K/V receive gradients!
                    teacher_kv_pos=teacher_kv_pos,
                    teacher_ca_pos=teacher_ca_pos,
                    teacher_kv_neg=teacher_kv_neg,
                    teacher_ca_neg=teacher_ca_neg,
                    max_jump_intervals=max_jump,
                    chunk_frames=chunk_frames,
                    target_eval_point=target_eval_point,
                    state_micro_batch=state_micro_batch,
                    backward_scale=backward_scale,
                    sync_on_last=is_very_last,
                )
                step_loss += m["loss"] / (grad_accum * num_chunks)
                if "mean_skip_u" in m:
                    step_skip_u += m["mean_skip_u"]
                    step_skip_cnt += 1

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in student_ddp.parameters() if p.requires_grad],
            float(cfg.stage1_tf.max_grad_norm),
        )
        optimizer.step()

        # Reduce loss and mean_skip_u across ranks for clean global-batch logging
        local_mean_u = (step_skip_u / step_skip_cnt) if step_skip_cnt > 0 else 0.0
        loss_t = torch.tensor([step_loss, local_mean_u], device=device, dtype=torch.float32)
        if dist.is_initialized():
            dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        avg_loss = loss_t[0].item()
        avg_skip_u = loss_t[1].item()

        if rank == 0:
            skip_str = f" mean_u={avg_skip_u:.3f}" if step_skip_cnt > 0 else ""
            dt_s = time.time() - t_step
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"[Stage1 upd {update_idx:3d}/{total_updates}] loss={avg_loss:.5f}{skip_str} "
                f"grad={float(grad_norm):.3f} step_t={dt_s:.1f}s peak_mem={mem_gb:.1f}GB "
                f"elapsed={time.time()-t_start:.0f}s",
                flush=True,
            )
            rec = {
                "update": update_idx,
                "loss": avg_loss,
                "mean_skip_u": avg_skip_u,
                "grad_norm": float(grad_norm),
                "step_s": dt_s,
                "peak_mem_gb": mem_gb,
                "elapsed_s": time.time() - t_start,
            }
            log_history.append(rec)
            with open(out_dir / "train_metrics.jsonl", "a", encoding="utf-8") as jf:
                jf.write(json.dumps(rec) + "\n")
                jf.flush()

        if rank == 0 and (update_idx % save_every == 0 or update_idx == total_updates):
            ckpt_name = "stage1_final.pt" if update_idx == total_updates else f"stage1_step{update_idx:03d}.pt"
            raw_student = student_ddp.module if hasattr(student_ddp, "module") else student_ddp
            torch.save(
                {
                    "update": update_idx,
                    "max_jump_intervals": max_jump,
                    "num_source_states": m_states,
                    "backbone_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in raw_student.backbone.model.state_dict().items()},
                    "policy_head_state_dict": {k: v.float().cpu() for k, v in raw_student.policy_head.state_dict().items()},
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "guidance_mode": guidance_mode,
                    "skip_block_idx": skip_block_idx,
                },
                str(out_dir / ckpt_name),
            )
            with open(out_dir / "train_log.json", "w") as f:
                json.dump(log_history, f, indent=2)
            if (not args.no_preview) and preview_embeds and update_idx in (save_every, total_updates):
                render_preview_samples(raw_student, preview_embeds, wan_dir, out_dir, f"step{update_idx:03d}", device, num_steps=preview_nfe)
        if dist.is_initialized():
            dist.barrier()

    if rank == 0:
        final_ckpt = out_dir / "stage1_final.pt"
        done_tmp = out_dir / ".TRAIN_DONE.tmp"
        done_payload = {
            "stage": "stage1_piflow",
            "final_ckpt": str(final_ckpt.resolve()),
            "update": total_updates,
            "max_jump_intervals": max_jump,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        done_tmp.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(done_tmp, out_dir / "TRAIN_DONE")
        print(f"=== Stage 1 COMPLETE! Saved to {final_ckpt} ===", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
