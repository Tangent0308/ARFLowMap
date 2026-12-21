"""Phase 2 (Scheme A): 4-Step Deterministic PiFlowStudent SF-DMD + Optional pi-Flow Diversity Anchor.

Takes a Progressive pi-Flow checkpoint (from 16-step -> 16/8/4 bridge) and refines it to 4-NFE
deterministic generation via Bidirectional Wan2.1 Real/Fake Score Distribution Matching Distillation
(SF-DMD) with exact chunk-by-chunk surrogate gradient backprop (peak VRAM = 1 chunk activations).

Launch on 8xH100 (or 4x8=32 H100 via ARNOLD):
    torchrun --standalone --nproc_per_node=8 -m ar_flowmap.trainers.stage2_piflow_dmd \
        --config configs/p3_progressive_piflow16_dmd.yaml \
        --init_ckpt outputs/p3_progressive_piflow16_dmd/bridge_j64/stage1_final.pt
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
from typing import Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from PIL import Image
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel as DDP

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_flowmap.guidance.guided_teacher import GuidedARTeacher
from ar_flowmap.losses.dmd_loss import (
    compute_dmd_x0_gradient,
    compute_fake_score_loss,
    compute_piflow_dmd_generator_step,
)
from ar_flowmap.models.bidir_wan_score import BidirWanScoreWrapper, load_bidir_wan_model
from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
    reset_crossattn_cache,
    reset_kv_cache,
)
from ar_flowmap.models.piflow_policy import PiFlowStudent
from ar_flowmap.models.uncertainty_head import UncertaintyHead, UncertaintyNormalizer
from ar_flowmap.utils.data import (
    PromptListDataset,
    decode_latents_to_uint8,
    encode_prompts,
    get_or_create_negative_embed,
    load_wan_text_encoder,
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
def rollout_piflow_with_step_inputs(
    student_mod: PiFlowStudent,
    noise_video: torch.Tensor,
    prompt_embeds: torch.Tensor,
    kv_cache: List[Dict[str, torch.Tensor]],
    crossattn_cache: List[Dict],
    num_steps: int = 4,
    chunk_frames: int = 3,
) -> Tuple[torch.Tensor, List[List[Tuple[int, int, torch.Tensor]]]]:
    """Run exact deterministic 4-NFE rollout and record per-chunk step inputs [(grid_b, grid_a, x_in)]."""
    reset_kv_cache(kv_cache)
    reset_crossattn_cache(crossattn_cache)

    b, total_frames = noise_video.shape[:2]
    num_chunks = total_frames // chunk_frames
    k_total = student_mod.num_intervals
    assert k_total % num_steps == 0
    step_stride = k_total // num_steps
    device = noise_video.device

    out_chunks: List[torch.Tensor] = []
    step_inputs_by_chunk: List[List[Tuple[int, int, torch.Tensor]]] = []

    for c in range(num_chunks):
        f0 = c * chunk_frames
        x = noise_video[:, f0 : f0 + chunk_frames].float()
        chunk_steps: List[Tuple[int, int, torch.Tensor]] = []

        for s_idx in range(num_steps):
            grid_b = k_total - s_idx * step_stride
            grid_a = grid_b - step_stride
            chunk_steps.append((grid_b, grid_a, x.clone()))

            sigma_b = student_mod.taus[grid_b].to(device=device).expand(b)
            x_tok, e_head, grid_sizes = student_mod.forward_pre_head_chunk(
                noisy_chunk=x,
                sigma=sigma_b,
                prompt_embeds=prompt_embeds,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=f0,
            )
            start_t = torch.full((b,), grid_b, device=device, dtype=torch.long)
            end_t = torch.full((b,), grid_a, device=device, dtype=torch.long)
            dx = student_mod.policy_head.integrate_delta_x(
                x_tok, e_head, grid_sizes, start_idx=start_t, end_idx=end_t, end_fraction=1.0
            )
            x = x - dx

        out_chunks.append(x)
        step_inputs_by_chunk.append(chunk_steps)

        if c < num_chunks - 1:
            student_mod.backbone.cache_clean_chunk(
                clean_chunk=x,
                prompt_embeds=prompt_embeds,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=f0,
                context_sigma=0.0,
            )

    return torch.cat(out_chunks, dim=1), step_inputs_by_chunk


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


def make_prompt_stream(prompts: List[str], rank: int, world_size: int, seed: int):
    rng = random.Random(seed + rank * 1009)
    n = len(prompts)
    indices = list(range(rank, n, world_size))
    while True:
        rng.shuffle(indices)
        for idx in indices:
            yield prompts[idx]


@torch.no_grad()
def update_ema_dict(ema_state: Dict[str, torch.Tensor], module: torch.nn.Module, decay: float) -> None:
    for k, v in module.state_dict().items():
        v_cpu = v.detach().float().cpu()
        if k not in ema_state:
            ema_state[k] = v_cpu.clone()
        else:
            ema_state[k].mul_(decay).add_(v_cpu, alpha=1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/p3_progressive_piflow16_dmd.yaml")
    parser.add_argument("--init_ckpt", type=str, required=True, help="Stage 1 / Bridge pi-Flow checkpoint")
    parser.add_argument("--resume", type=str, default=None, help="Optional Phase 2 SF-DMD checkpoint to resume")
    parser.add_argument("--uncertainty_ckpt", type=str, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--global_batch_size", type=int, default=None)
    parser.add_argument("--dfake_ratio", type=int, default=None)
    parser.add_argument("--real_cfg_scale", type=float, default=None)
    parser.add_argument("--lambda_fm", type=float, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--prompt_prefetch_steps", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--no_preview", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_dist()
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = OmegaConf.load(str(resolve_path(args.config)))
    dmd_cfg = cfg.stage2_dmd
    total_updates = args.updates if args.updates is not None else int(dmd_cfg.updates)
    global_bs = args.global_batch_size if args.global_batch_size is not None else int(dmd_cfg.global_batch_size)
    dfake_ratio = args.dfake_ratio if args.dfake_ratio is not None else int(dmd_cfg.dfake_gen_update_ratio)
    real_cfg_scale = args.real_cfg_scale if args.real_cfg_scale is not None else float(dmd_cfg.real_cfg_scale)
    fake_cfg_scale = float(dmd_cfg.fake_cfg_scale)
    lambda_fm = args.lambda_fm if args.lambda_fm is not None else float(dmd_cfg.lambda_fm)
    save_every = args.save_every if args.save_every is not None else int(dmd_cfg.save_every)
    dmd_shift = float(dmd_cfg.dmd_timestep_shift)
    step_selection = str(dmd_cfg.step_selection)
    ema_decay = float(dmd_cfg.ema_decay)
    ema_start_step = int(dmd_cfg.ema_start_step)

    micro_bs = 1
    assert global_bs % (world_size * micro_bs) == 0, f"global_bs={global_bs} not divisible by world_size={world_size}"
    grad_accum = global_bs // (world_size * micro_bs)

    out_dir = Path(args.output_dir) if args.output_dir else resolve_path(cfg.paths.output_root) / "stage2_sf_dmd"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Phase 2 (PiFlow 4-NFE SF-DMD): updates={total_updates}, global_bs={global_bs} "
            f"(world={world_size}, accum={grad_accum}), dfake_ratio={dfake_ratio}, "
            f"real_cfg={real_cfg_scale}, dmd_shift={dmd_shift}, lambda_fm={lambda_fm} ===",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()

    wan_dir = resolve_path(cfg.paths.wan_base_dir)
    real_score_dir = resolve_path(cfg.paths.real_score_dir)
    fake_score_dir = resolve_path(cfg.paths.fake_score_dir)
    teacher_ckpt = resolve_path(cfg.paths.teacher_ckpt)
    neg_cache = resolve_path(cfg.paths.neg_embed_cache)
    prompt_file = resolve_path(cfg.paths.vidprom_prompts)

    chunk_frames = int(cfg.model.chunk_frames)
    num_chunks = int(cfg.model.num_chunks)
    num_intervals = int(cfg.model.num_intervals)
    ar_shift = float(cfg.model.timestep_shift)
    infer_nfe = int(cfg.model.infer_nfe)
    skip_block_idx = int(cfg.model.skip_block_idx)

    # 1. Negative embedding & CPU-resident umT5-XXL
    if rank == 0:
        get_or_create_negative_embed(neg_cache, wan_dir, device=device)
    if dist.is_initialized():
        dist.barrier()
    neg_embed = torch.load(str(neg_cache), map_location="cpu", weights_only=True).to(device=device, dtype=torch.bfloat16)

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device="cpu")

    def batch_encode_on_gpu(prompt_list: List[str]) -> List[torch.Tensor]:
        text_enc.to(device)
        out = [encode_prompts([p], text_enc, tokenizer, device=device).cpu() for p in prompt_list]
        text_enc.to("cpu")
        torch.cuda.empty_cache()
        return out

    preview_prompts = [
        "A serene African savanna scene with tall grasses and scattered trees. A tall giraffe bends its long neck gracefully to drink from a calm river.",
        "A soccer player in a vibrant green jersey is mid-kick, attempting to shoot a goal as the goalkeeper in a red jersey dives to save it.",
    ]
    preview_embeds = batch_encode_on_gpu(preview_prompts) if (rank == 0 and not args.no_preview) else []

    # 2. Load frozen Bidirectional Real Score (bf16)
    real_model = load_bidir_wan_model(real_score_dir, dtype=torch.bfloat16, gradient_checkpointing=False)
    real_model.to(device).eval().requires_grad_(False)
    real_score = BidirWanScoreWrapper(real_model)

    # 3. Load trainable Bidirectional Fake Score (FP32 master weights + checkpointing + DDP + ZeRO-1)
    fake_model = load_bidir_wan_model(
        fake_score_dir, dtype=torch.float32, gradient_checkpointing=bool(dmd_cfg.gradient_checkpointing)
    )
    fake_model.to(device).train()
    fake_raw = BidirWanScoreWrapper(fake_model)

    # 4. Load PiFlowStudent initialized from Phase 1 / Bridge (or --resume) checkpoint
    load_path = resolve_path(args.resume) if args.resume else resolve_path(args.init_ckpt)
    init_ckpt = torch.load(str(load_path), map_location="cpu", weights_only=True)
    student_backbone = load_causal_wan_model(wan_dir, ckpt_path=None, num_frame_per_block=chunk_frames, dtype=torch.float32)
    student_backbone.load_state_dict(init_ckpt["backbone_state_dict"], strict=True)
    if bool(dmd_cfg.gradient_checkpointing):
        student_backbone.enable_gradient_checkpointing()
        student_backbone.checkpoint_every = 1
    student_backbone.to(device).train()
    student = PiFlowStudent(
        CausalWanFlowWrapper(student_backbone), num_intervals=num_intervals, shift=ar_shift
    ).to(device=device, dtype=torch.float32)
    student.policy_head.load_state_dict(init_ckpt["policy_head_state_dict"], strict=True)
    start_update = int(init_ckpt.get("update", 0)) if args.resume else 0
    if args.resume and "fake_score_state_dict" in init_ckpt:
        fake_raw.model.load_state_dict(init_ckpt["fake_score_state_dict"], strict=True)
    del init_ckpt

    # 5. Optional frozen GuidedARTeacher for lightweight pi-Flow diversity anchor (lambda_fm > 0)
    guided_teacher = None
    teacher = None
    teacher_kv_pos = teacher_ca_pos = teacher_kv_neg = teacher_ca_neg = None
    hist_seq_len = (num_chunks - 1) * chunk_frames * 1560
    if lambda_fm > 0.0:
        teacher_model = load_causal_wan_model(wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=chunk_frames, dtype=torch.bfloat16)
        teacher_model.to(device).eval().requires_grad_(False)
        teacher = CausalWanFlowWrapper(teacher_model)
        unc_path = Path(args.uncertainty_ckpt) if args.uncertainty_ckpt else resolve_path(str(cfg.paths.uncertainty_ckpt))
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
        guided_teacher = GuidedARTeacher(
            teacher=teacher,
            uncertainty_head=unc_head,
            uncertainty_normalizer=unc_norm,
            skip_block_idx=skip_block_idx,
            guidance_mode=str(cfg.guidance.mode),
            w_scale=float(cfg.guidance.w_scale),
            gamma_scale=1.0,  # Pure Motion-Aware anchor, NO aggressive anti-drifting!
        )
        teacher_kv_pos = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
        teacher_ca_pos = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)
        teacher_kv_neg = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
        teacher_ca_neg = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)

    # 6. DDP + ZeRO-1 Optimizers for both Student & Fake Score
    if dist.is_initialized():
        student_ddp = DDP(student, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        fake_ddp = DDP(fake_raw, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        student_opt = ZeroRedundancyOptimizer(
            [p for p in student_ddp.parameters() if p.requires_grad],
            optimizer_class=torch.optim.Adam,
            lr=float(dmd_cfg.lr_student),
            betas=(float(dmd_cfg.beta1), float(dmd_cfg.beta2)),
            weight_decay=float(dmd_cfg.weight_decay),
        )
        critic_opt = ZeroRedundancyOptimizer(
            fake_ddp.parameters(),
            optimizer_class=torch.optim.Adam,
            lr=float(dmd_cfg.lr_critic),
            betas=(float(dmd_cfg.critic_beta1), float(dmd_cfg.critic_beta2)),
            weight_decay=float(dmd_cfg.weight_decay),
        )
    else:
        student_ddp = student
        fake_ddp = fake_raw
        student_opt = torch.optim.Adam(
            [p for p in student_ddp.parameters() if p.requires_grad],
            lr=float(dmd_cfg.lr_student),
            betas=(float(dmd_cfg.beta1), float(dmd_cfg.beta2)),
            weight_decay=float(dmd_cfg.weight_decay),
        )
        critic_opt = torch.optim.Adam(
            fake_ddp.parameters(),
            lr=float(dmd_cfg.lr_critic),
            betas=(float(dmd_cfg.critic_beta1), float(dmd_cfg.critic_beta2)),
            weight_decay=float(dmd_cfg.weight_decay),
        )

    # 7. Prompts stream & reusable KV caches
    prompt_ds = PromptListDataset(prompt_file)
    prompt_gen = make_prompt_stream(prompt_ds.prompts, rank=rank, world_size=world_size, seed=args.seed)
    student_kv = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    student_ca = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)

    ema_backbone: Dict[str, torch.Tensor] = {}
    ema_head: Dict[str, torch.Tensor] = {}
    log_history = []
    t_start = time.time()

    n_fresh_critic = max(0, dfake_ratio - 1)
    n_prompts_per_step = grad_accum * (1 + n_fresh_critic)
    prefetch_steps = max(1, int(args.prompt_prefetch_steps))
    prompt_emb_queue: List[torch.Tensor] = []

    for update_idx in range(start_update + 1, total_updates + 1):
        t_step = time.time()
        raw_student = student_ddp.module if hasattr(student_ddp, "module") else student_ddp

        if len(prompt_emb_queue) < n_prompts_per_step:
            steps_remaining = total_updates - update_idx + 1
            n_refill = min(prefetch_steps, steps_remaining)
            refill_prompts = [next(prompt_gen) for _ in range(n_refill * n_prompts_per_step)]
            prompt_emb_queue.extend(batch_encode_on_gpu(refill_prompts))

        step_embeds_cpu = prompt_emb_queue[:n_prompts_per_step]
        del prompt_emb_queue[:n_prompts_per_step]
        phase_a_embeds = step_embeds_cpu[:grad_accum]
        phase_b_embeds = step_embeds_cpu[grad_accum:]

        # ================= PHASE A: Student 4-NFE Deterministic SF-DMD Update =================
        student_opt.zero_grad(set_to_none=True)
        student_ddp.train()
        fake_raw.eval()

        reused_rollouts: List[Tuple[torch.Tensor, torch.Tensor]] = []
        step_dmd_pseudo = 0.0
        step_dmd_grad_abs = 0.0
        step_fm_loss = 0.0

        for ga in range(grad_accum):
            pos_emb = phase_a_embeds[ga].to(device=device, dtype=torch.bfloat16)
            noise_vid = torch.randn((micro_bs, num_chunks * chunk_frames, 16, 60, 104), device=device, dtype=torch.float32)

            # 1. On-policy 4-NFE deterministic rollout -> x_hat_0 + step inputs
            raw_student.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat_0, step_inputs = rollout_piflow_with_step_inputs(
                    raw_student, noise_vid, pos_emb, student_kv, student_ca,
                    num_steps=infer_nfe, chunk_frames=chunk_frames,
                )
            raw_student.train()
            reused_rollouts.append((x_hat_0.detach().cpu(), pos_emb.detach().cpu()))

            # 2. Bidirectional Real vs Fake Score DMD gradient w.r.t. full 21-frame x_hat_0
            dmd_grad_x0, dmd_m = compute_dmd_x0_gradient(
                x_hat_0=x_hat_0,
                real_score=real_score,
                fake_score=fake_raw,
                pos_embeds=pos_emb,
                neg_embeds=neg_embed,
                real_cfg_scale=real_cfg_scale,
                fake_cfg_scale=fake_cfg_scale,
                shift=dmd_shift,
                min_u=float(dmd_cfg.min_u),
                max_u=float(dmd_cfg.max_u),
            )
            step_dmd_pseudo += dmd_m["dmd_pseudo_loss"] / grad_accum
            step_dmd_grad_abs += dmd_m["dmd_grad_abs"] / grad_accum

            # 3. Populate read-only KV caches on x_hat_0 for chunks 0..5
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_student.backbone.cache_clean_video_prefix(
                    x_hat_0, pos_emb, student_kv, student_ca, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                )
                if lambda_fm > 0.0 and teacher is not None:
                    teacher.cache_clean_video_prefix(
                        x_hat_0, pos_emb, teacher_kv_pos, teacher_ca_pos, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                    )
                    teacher.cache_clean_video_prefix(
                        x_hat_0, neg_embed, teacher_kv_neg, teacher_ca_neg, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                    )

            # 4. Exact chunk-by-chunk surrogate DMD (+ optional pi-Flow anchor) backward!
            gen_m = compute_piflow_dmd_generator_step(
                student_ddp=student_ddp,
                x_hat_0=x_hat_0,
                step_inputs_by_chunk=step_inputs,
                dmd_grad_x0=dmd_grad_x0,
                pos_embeds=pos_emb,
                student_kv=student_kv,
                chunk_frames=chunk_frames,
                backward_scale=1.0 / grad_accum,
                sync_on_last=(ga == grad_accum - 1),
                step_selection=step_selection,
                lambda_fm=lambda_fm,
                guided_teacher=guided_teacher,
                neg_embeds=neg_embed,
                teacher_kv_pos=teacher_kv_pos,
                teacher_ca_pos=teacher_ca_pos,
                teacher_kv_neg=teacher_kv_neg,
                teacher_ca_neg=teacher_ca_neg,
            )
            step_fm_loss += gen_m.get("fm_anchor_loss", 0.0) / grad_accum

        student_grad = float(torch.nn.utils.clip_grad_norm_(
            [p for p in student_ddp.parameters() if p.requires_grad],
            float(dmd_cfg.max_grad_norm),
        ))
        student_opt.step()
        student_opt.zero_grad(set_to_none=True)

        # Update CPU EMA on rank 0 after ema_start_step
        if rank == 0 and update_idx >= ema_start_step:
            eff_decay = ema_decay if ema_backbone else 0.0
            update_ema_dict(ema_backbone, raw_student.backbone.model, eff_decay)
            update_ema_dict(ema_head, raw_student.policy_head, eff_decay)

        # ================= PHASE B: Online Bidirectional Fake Score Updates (dfake_ratio steps) =================
        step_critic_loss = 0.0
        critic_grad = 0.0
        fake_ddp.train()
        for c_step in range(dfake_ratio):
            critic_opt.zero_grad(set_to_none=True)
            c_loss_acc = 0.0
            for ga in range(grad_accum):
                if c_step == 0:
                    x_hat_c, pos_emb_c = reused_rollouts[ga]
                    x_hat_c = x_hat_c.to(device=device, dtype=torch.float32)
                    pos_emb_c = pos_emb_c.to(device=device, dtype=torch.bfloat16)
                else:
                    emb_idx = (c_step - 1) * grad_accum + ga
                    pos_emb_c = phase_b_embeds[emb_idx].to(device=device, dtype=torch.bfloat16)
                    noise_c = torch.randn((micro_bs, num_chunks * chunk_frames, 16, 60, 104), device=device, dtype=torch.float32)
                    raw_student.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        x_hat_c = raw_student.sample_video(
                            noise_video=noise_c,
                            prompt_embeds=pos_emb_c,
                            kv_cache=student_kv,
                            crossattn_cache=student_ca,
                            num_steps=infer_nfe,
                            chunk_frames=chunk_frames,
                            return_trajectory_states=False,
                        )
                c_loss_val = compute_fake_score_loss(
                    fake_score_model=fake_ddp,
                    rollout_latents=x_hat_c,
                    pos_embeds=pos_emb_c,
                    shift=dmd_shift,
                    min_u=float(dmd_cfg.min_u),
                    max_u=float(dmd_cfg.max_u),
                    backward_scale=1.0 / grad_accum,
                    sync_on_last=(ga == grad_accum - 1),
                )
                c_loss_acc += c_loss_val / grad_accum

            critic_grad = float(torch.nn.utils.clip_grad_norm_(fake_ddp.parameters(), 1.0))
            critic_opt.step()
            critic_opt.zero_grad(set_to_none=True)
            step_critic_loss += c_loss_acc / dfake_ratio

        # ================= Logging & Checkpointing =================
        metrics_t = torch.tensor(
            [step_dmd_pseudo, step_dmd_grad_abs, step_fm_loss, step_critic_loss],
            device=device, dtype=torch.float32,
        )
        if dist.is_initialized():
            dist.all_reduce(metrics_t, op=dist.ReduceOp.AVG)
        avg_dmd, avg_gabs, avg_fm, avg_crit = [x.item() for x in metrics_t]

        if rank == 0:
            dt_s = time.time() - t_step
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            fm_str = f" fm={avg_fm:.4f}" if lambda_fm > 0.0 else ""
            print(
                f"[Stage2-DMD upd {update_idx:4d}/{total_updates}] dmd={avg_dmd:.4f} |g|={avg_gabs:.4f}{fm_str} "
                f"s_grad={student_grad:.3f} critic={avg_crit:.4f} c_grad={critic_grad:.3f} "
                f"step_t={dt_s:.1f}s peak_mem={mem_gb:.1f}GB elapsed={time.time()-t_start:.0f}s",
                flush=True,
            )
            rec = {
                "update": update_idx,
                "dmd_pseudo_loss": avg_dmd,
                "dmd_grad_abs": avg_gabs,
                "fm_anchor_loss": avg_fm,
                "critic_loss": avg_crit,
                "student_grad": student_grad,
                "critic_grad": critic_grad,
                "step_s": dt_s,
                "peak_mem_gb": mem_gb,
                "elapsed_s": time.time() - t_start,
            }
            log_history.append(rec)
            with open(out_dir / "train_metrics.jsonl", "a", encoding="utf-8") as jf:
                jf.write(json.dumps(rec) + "\n")
                jf.flush()

        if rank == 0 and (update_idx % save_every == 0 or update_idx == total_updates):
            ckpt_name = "stage2_final.pt" if update_idx == total_updates else f"stage2_step{update_idx:04d}.pt"
            save_dict = {
                "update": update_idx,
                "objective": "piflow_sf_dmd",
                "backbone_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in raw_student.backbone.model.state_dict().items()},
                "policy_head_state_dict": {k: v.float().cpu() for k, v in raw_student.policy_head.state_dict().items()},
                "fake_score_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in fake_raw.model.state_dict().items()},
                "config": OmegaConf.to_container(cfg, resolve=True),
                "real_cfg_scale": real_cfg_scale,
                "lambda_fm": lambda_fm,
            }
            if ema_backbone:
                save_dict["ema_backbone_state_dict"] = {k: v.to(torch.bfloat16) for k, v in ema_backbone.items()}
                save_dict["ema_policy_head_state_dict"] = {k: v.float() for k, v in ema_head.items()}
            torch.save(save_dict, str(out_dir / ckpt_name))
            with open(out_dir / "train_log.json", "w") as f:
                json.dump(log_history, f, indent=2)
            if (not args.no_preview) and preview_embeds and update_idx in (save_every, total_updates):
                render_preview_samples(raw_student, preview_embeds, wan_dir, out_dir, f"step{update_idx:04d}", device, num_steps=infer_nfe)
        if dist.is_initialized():
            dist.barrier()

    if rank == 0:
        final_ckpt = out_dir / "stage2_final.pt"
        done_tmp = out_dir / ".TRAIN_DONE.tmp"
        done_payload = {
            "stage": "stage2_piflow_dmd",
            "final_ckpt": str(final_ckpt.resolve()),
            "update": total_updates,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        done_tmp.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(done_tmp, out_dir / "TRAIN_DONE")
        print(f"=== Phase 2 PiFlow SF-DMD COMPLETE! Saved to {final_ckpt} ===", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
