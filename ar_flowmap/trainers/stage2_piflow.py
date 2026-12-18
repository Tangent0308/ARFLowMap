"""Stage 2: Self-Forcing pi-Flow Distillation + Online Anti-Drifting Guidance (64 updates, n=5, gamma=5).

Launch on 8xH100:
    torchrun --nproc_per_node=8 -m ar_flowmap.trainers.stage2_piflow \
        --config configs/p0_causal_forcing_piflow.yaml \
        --stage1_ckpt outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt \
        --uncertainty_ckpt outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import List, Tuple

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
from ar_flowmap.losses.piflow_loss import compute_drift_model_loss, compute_piflow_chunk_loss
from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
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
    """Infinite deterministic sharded prompt stream across ranks."""
    rng = np.random.default_rng(seed)
    n = len(prompts)
    while True:
        perm = rng.permutation(n)
        for i in range(rank, n, world_size):
            yield prompts[int(perm[i])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/p0_causal_forcing_piflow.yaml")
    parser.add_argument("--stage1_ckpt", type=str, required=True)
    parser.add_argument("--uncertainty_ckpt", type=str, default=None)
    parser.add_argument("--guidance_mode", type=str, default=None, choices=["motion_aware", "skip_layer", "cfg", "none"])
    parser.add_argument("--w_scale", type=float, default=None)
    parser.add_argument("--gamma_scale", type=float, default=None)
    parser.add_argument("--drift_updates_n", type=int, default=None)
    parser.add_argument("--disable_antidrift", action="store_true", help="Sets gamma=1 and disables Drift Model (Table 4/6 ablation)")
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--target_eval_point", type=str, default=None, choices=["midpoint", "upper"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_dist()
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = OmegaConf.load(str(resolve_path(args.config)))
    guidance_mode = args.guidance_mode or str(cfg.guidance.mode)
    w_scale = args.w_scale if args.w_scale is not None else float(cfg.guidance.w_scale)
    use_antidrift = not args.disable_antidrift
    gamma_scale = 1.0 if not use_antidrift else (
        args.gamma_scale if args.gamma_scale is not None else float(cfg.guidance.gamma_stage2)
    )
    drift_n = 0 if not use_antidrift else (
        args.drift_updates_n if args.drift_updates_n is not None else int(cfg.stage2_sf.drift_updates_n)
    )
    total_updates = args.updates if args.updates is not None else int(cfg.stage2_sf.updates)
    target_eval_point = args.target_eval_point or str(cfg.stage2_sf.target_eval_point)

    global_bs = int(cfg.stage2_sf.global_batch_size)
    micro_bs = 1
    assert global_bs % (world_size * micro_bs) == 0
    grad_accum = global_bs // (world_size * micro_bs)

    run_name = f"stage2_sf_{guidance_mode}_g{int(gamma_scale)}_n{drift_n}"
    out_dir = Path(args.output_dir) if args.output_dir else resolve_path(cfg.paths.output_root) / run_name
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Stage 2 (SF pi-Flow): updates={total_updates}, global_bs={global_bs} "
            f"(world={world_size}, accum={grad_accum}), mode={guidance_mode}, w={w_scale}, "
            f"gamma={gamma_scale}, drift_n={drift_n}, eval_pt={target_eval_point} ===",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()

    wan_dir = resolve_path(cfg.paths.wan_base_dir)
    teacher_ckpt = resolve_path(cfg.paths.teacher_ckpt)
    neg_cache = resolve_path(cfg.paths.neg_embed_cache)
    prompt_file = resolve_path(cfg.paths.vidprom_prompts)

    chunk_frames = int(cfg.model.chunk_frames)
    num_chunks = int(cfg.model.num_chunks)
    num_intervals = int(cfg.model.num_intervals)
    shift = float(cfg.model.timestep_shift)
    max_jump = int(cfg.model.max_jump_intervals)
    m_states = int(cfg.model.num_source_states)
    infer_nfe = int(cfg.model.infer_nfe)
    state_micro_batch = int(cfg.stage2_sf.state_micro_batch)
    skip_block_idx = int(cfg.model.skip_block_idx)

    # 1. Text encoder (umT5-XXL bf16, kept on CPU during training & briefly moved to GPU to batch-encode each update's prompts -> saves 11.4 GB VRAM!)
    if rank == 0:
        get_or_create_negative_embed(neg_cache, wan_dir, device=device)
    if dist.is_initialized():
        dist.barrier()
    neg_embed = torch.load(str(neg_cache), map_location="cpu", weights_only=True).to(device=device, dtype=torch.bfloat16)
    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device="cpu")

    @torch.no_grad()
    def batch_encode_on_gpu(prompt_list: List[str]) -> List[torch.Tensor]:
        text_enc.to(device=device)
        out = []
        for p_str in prompt_list:
            out.append(encode_prompts([p_str], text_enc, tokenizer, device=device).cpu())
        text_enc.to(device="cpu")
        torch.cuda.empty_cache()
        return out

    preview_prompts = [
        "A cinematic 35mm film-style shot of a golden retriever running joyfully across a sunlit green meadow, shallow depth of field, natural motion.",
        "A close-up 3D animated scene of a short, fluffy monster kneeling next to a melting red candle, warm cinematic lighting, expressive eyes.",
    ]
    preview_embeds = batch_encode_on_gpu(preview_prompts) if rank == 0 else []

    # 2. Frozen AR Teacher v_phi (bf16)
    teacher_model = load_causal_wan_model(wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=chunk_frames, dtype=torch.bfloat16)
    teacher_model.to(device).eval().requires_grad_(False)
    teacher = CausalWanFlowWrapper(teacher_model)

    # 3. Uncertainty Head & Normalizer (if motion_aware)
    unc_head = None
    unc_norm = None
    if guidance_mode == "motion_aware":
        unc_path = Path(args.uncertainty_ckpt) if args.uncertainty_ckpt else (
            resolve_path(cfg.paths.output_root) / f"stage0_uncertainty_b{skip_block_idx}" / "uncertainty_head.pt"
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

    guided_teacher = GuidedARTeacher(
        teacher=teacher,
        uncertainty_head=unc_head,
        uncertainty_normalizer=unc_norm,
        skip_block_idx=skip_block_idx,
        guidance_mode=guidance_mode,
        w_scale=w_scale,
        gamma_scale=gamma_scale,
    )

    # 4. Load PiFlowStudent initialized from Stage 1 checkpoint (FP32 master weights)
    s1_ckpt = torch.load(str(resolve_path(args.stage1_ckpt)), map_location="cpu", weights_only=True)
    student_backbone_model = load_causal_wan_model(wan_dir, ckpt_path=None, num_frame_per_block=chunk_frames, dtype=torch.float32)
    student_backbone_model.load_state_dict(s1_ckpt["backbone_state_dict"], strict=True)
    if bool(cfg.stage2_sf.gradient_checkpointing):
        student_backbone_model.enable_gradient_checkpointing()
    student_backbone_model.to(device).train()

    student = PiFlowStudent(
        CausalWanFlowWrapper(student_backbone_model),
        num_intervals=num_intervals,
        shift=shift,
    ).to(device=device, dtype=torch.float32)
    student.policy_head.load_state_dict(s1_ckpt["policy_head_state_dict"], strict=True)
    del s1_ckpt

    if dist.is_initialized():
        student_ddp = DDP(student, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        student_opt = ZeroRedundancyOptimizer(
            [p for p in student_ddp.parameters() if p.requires_grad],
            optimizer_class=torch.optim.Adam,
            lr=float(cfg.stage2_sf.lr_student),
            betas=(float(cfg.stage2_sf.beta1), float(cfg.stage2_sf.beta2)),
            weight_decay=float(cfg.stage2_sf.weight_decay),
        )
    else:
        student_ddp = student
        student_opt = torch.optim.Adam(
            [p for p in student_ddp.parameters() if p.requires_grad],
            lr=float(cfg.stage2_sf.lr_student),
            betas=(float(cfg.stage2_sf.beta1), float(cfg.stage2_sf.beta2)),
            weight_decay=float(cfg.stage2_sf.weight_decay),
        )

    # 5. Initialize Online Drift Model v_psi from AR Teacher v_phi (if use_antidrift)
    drift_ddp = None
    drift_raw = None
    drift_opt = None
    if use_antidrift and drift_n > 0:
        drift_backbone = load_causal_wan_model(
            wan_dir, ckpt_path=teacher_ckpt, num_frame_per_block=chunk_frames, dtype=torch.float32
        )
        if bool(cfg.stage2_sf.gradient_checkpointing):
            drift_backbone.enable_gradient_checkpointing()
        drift_backbone.to(device).train()
        drift_raw = CausalWanFlowWrapper(drift_backbone)
        lr_drift = float(cfg.stage2_sf.lr_student) / float(drift_n)
        if rank == 0:
            print(f"[Stage2] Drift Model v_psi initialized from AR Teacher (n={drift_n}, lr_drift={lr_drift:.2e})", flush=True)
        if dist.is_initialized():
            drift_ddp = DDP(drift_raw, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
            drift_opt = ZeroRedundancyOptimizer(
                drift_ddp.parameters(),
                optimizer_class=torch.optim.Adam,
                lr=lr_drift,
                betas=(float(cfg.stage2_sf.drift_beta1), float(cfg.stage2_sf.drift_beta2)),
            )
        else:
            drift_ddp = drift_raw
            drift_opt = torch.optim.Adam(
                drift_ddp.parameters(),
                lr=lr_drift,
                betas=(float(cfg.stage2_sf.drift_beta1), float(cfg.stage2_sf.drift_beta2)),
            )

    # 6. Prompts stream from extended VidProM
    prompt_ds = PromptListDataset(prompt_file)
    if rank == 0:
        print(f"[Stage2] Loaded {len(prompt_ds)} prompts from {prompt_file}", flush=True)
    prompt_gen = make_prompt_stream(prompt_ds.prompts, rank=rank, world_size=world_size, seed=args.seed)

    # Reusable KV caches (max 18 history frames = 6 chunks * 3 frames * 1560 = 28080 tokens)
    hist_seq_len = (num_chunks - 1) * chunk_frames * 1560
    student_kv = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    student_ca = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)
    teacher_kv_pos = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16)
    teacher_ca_pos = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16)
    teacher_kv_neg = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16) if guidance_mode != "none" else None
    teacher_ca_neg = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16) if guidance_mode != "none" else None
    drift_kv = allocate_kv_cache(micro_bs, max_seq_len=hist_seq_len, device=device, dtype=torch.bfloat16) if use_antidrift else None
    drift_ca = allocate_crossattn_cache(micro_bs, device=device, dtype=torch.bfloat16) if use_antidrift else None

    log_history = []
    t_start = time.time()

    for update_idx in range(1, total_updates + 1):
        t_step = time.time()
        raw_student = student_ddp.module if hasattr(student_ddp, "module") else student_ddp

        # Batch-encode all prompts needed for this update (Phase A + Phase B fresh rollouts) and offload umT5 back to CPU
        n_fresh_drift = max(0, drift_n - 1) if (use_antidrift and drift_n > 0) else 0
        n_prompts_needed = grad_accum * (1 + n_fresh_drift)
        step_prompts = [next(prompt_gen) for _ in range(n_prompts_needed)]
        step_embeds_cpu = batch_encode_on_gpu(step_prompts)
        phase_a_embeds = step_embeds_cpu[:grad_accum]
        phase_b_embeds = step_embeds_cpu[grad_accum:]

        # ================= PHASE A: Student Self-Forcing Update =================
        student_opt.zero_grad(set_to_none=True)
        student_ddp.train()
        if drift_raw is not None:
            drift_raw.eval()

        reused_rollouts: List[Tuple[torch.Tensor, torch.Tensor]] = []
        step_student_loss = 0.0
        step_skip_u = 0.0
        step_skip_cnt = 0

        for ga in range(grad_accum):
            pos_emb = phase_a_embeds[ga].to(device=device, dtype=torch.bfloat16)  # [1, 512, 4096] bf16
            noise_vid = torch.randn((micro_bs, num_chunks * chunk_frames, 16, 60, 104), device=device, dtype=torch.float32)

            # 1. On-policy 4-NFE student rollout (no grad) -> clean rollout x_hat_0 + M=8 source states/chunk
            raw_student.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat_0, all_source_states = raw_student.sample_video(
                    noise_video=noise_vid,
                    prompt_embeds=pos_emb,
                    kv_cache=student_kv,
                    crossattn_cache=student_ca,
                    num_steps=infer_nfe,
                    chunk_frames=chunk_frames,
                    return_trajectory_states=True,
                    num_source_states=m_states,
                )
            raw_student.train()
            if use_antidrift:
                reused_rollouts.append((x_hat_0.detach().cpu(), pos_emb.detach().cpu()))

            # 2. Populate history KV caches for chunks 0..5 on student's own rollout x_hat_0!
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_student.backbone.cache_clean_video_prefix(
                    x_hat_0, pos_emb, student_kv, student_ca, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                )
                teacher.cache_clean_video_prefix(
                    x_hat_0, pos_emb, teacher_kv_pos, teacher_ca_pos, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                )
                if teacher_kv_neg is not None:
                    teacher.cache_clean_video_prefix(
                        x_hat_0, neg_embed, teacher_kv_neg, teacher_ca_neg, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                    )
                if drift_raw is not None:
                    drift_raw.cache_clean_video_prefix(
                        x_hat_0, pos_emb, drift_kv, drift_ca, num_chunks_to_cache=num_chunks - 1, chunk_frames=chunk_frames
                    )

            # 3. Compute & backprop Eq. (4) LSD loss across chunks 0..6 (autocast handled strictly around fwd inside loss!)
            backward_scale = 1.0 / (grad_accum * num_chunks)
            for c in range(num_chunks):
                is_very_last = (ga == grad_accum - 1) and (c == num_chunks - 1)
                m = compute_piflow_chunk_loss(
                    student=student_ddp,
                    guided_teacher=guided_teacher,
                    chunk_idx=c,
                    source_states=all_source_states[c],
                    pos_embeds=pos_emb,
                    neg_embeds=neg_embed,
                    student_kv=student_kv,
                    student_ca=None,  # Keep None during training so text_embedding & cross_attn K/V receive gradients!
                    teacher_kv_pos=teacher_kv_pos,
                    teacher_ca_pos=teacher_ca_pos,
                    teacher_kv_neg=teacher_kv_neg,
                    teacher_ca_neg=teacher_ca_neg,
                    drift_model=drift_raw if use_antidrift else None,
                    drift_kv=drift_kv,
                    drift_ca=drift_ca,
                    max_jump_intervals=max_jump,
                    chunk_frames=chunk_frames,
                    target_eval_point=target_eval_point,
                    state_micro_batch=state_micro_batch,
                    backward_scale=backward_scale,
                    sync_on_last=is_very_last,
                )
                step_student_loss += m["loss"] / (grad_accum * num_chunks)
                if "mean_skip_u" in m:
                    step_skip_u += m["mean_skip_u"]
                    step_skip_cnt += 1

        student_grad = torch.nn.utils.clip_grad_norm_(
            [p for p in student_ddp.parameters() if p.requires_grad],
            float(cfg.stage2_sf.max_grad_norm),
        )
        student_opt.step()
        student_opt.zero_grad(set_to_none=True)

        # ================= PHASE B: Online Drift Model Updates (n steps) =================
        step_drift_loss = 0.0
        drift_grad = 0.0
        if use_antidrift and drift_ddp is not None and drift_n > 0:
            drift_ddp.train()

            for d_step in range(drift_n):
                drift_opt.zero_grad(set_to_none=True)
                d_loss_acc = 0.0

                for ga in range(grad_accum):
                    if d_step == 0:
                        # Appendix C.4: Step 1 uses the exact rollout from the student update!
                        x_hat_d, pos_emb_d = reused_rollouts[ga]
                        x_hat_d = x_hat_d.to(device=device, dtype=torch.float32)
                        pos_emb_d = pos_emb_d.to(device=device, dtype=torch.bfloat16)
                    else:
                        # Appendix C.4: Remaining n-1 steps use fresh rollouts of the UPDATED student!
                        emb_idx = (d_step - 1) * grad_accum + ga
                        pos_emb_d = phase_b_embeds[emb_idx].to(device=device, dtype=torch.bfloat16)
                        noise_d = torch.randn((micro_bs, num_chunks * chunk_frames, 16, 60, 104), device=device, dtype=torch.float32)
                        raw_student.eval()
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            x_hat_d = raw_student.sample_video(
                                noise_video=noise_d,
                                prompt_embeds=pos_emb_d,
                                kv_cache=student_kv,
                                crossattn_cache=student_ca,
                                num_steps=infer_nfe,
                                chunk_frames=chunk_frames,
                                return_trajectory_states=False,
                            )

                    d_loss_val = compute_drift_model_loss(
                        drift_model=drift_ddp,
                        rollout_latents=x_hat_d,
                        pos_embeds=pos_emb_d,
                        drift_kv=drift_kv,
                        drift_ca=drift_ca,
                        shift=shift,
                        chunk_frames=chunk_frames,
                        backward_scale=1.0 / grad_accum,
                        sync_on_last=(ga == grad_accum - 1),
                    )
                    d_loss_acc += float(d_loss_val) / grad_accum

                drift_grad = float(torch.nn.utils.clip_grad_norm_(drift_ddp.parameters(), 1.0))
                drift_opt.step()
                drift_opt.zero_grad(set_to_none=True)
                step_drift_loss += d_loss_acc / drift_n

        # ================= Logging & Checkpointing =================
        local_mean_u = (step_skip_u / step_skip_cnt) if step_skip_cnt > 0 else 0.0
        metrics_t = torch.tensor([step_student_loss, step_drift_loss, local_mean_u], device=device, dtype=torch.float32)
        if dist.is_initialized():
            dist.all_reduce(metrics_t, op=dist.ReduceOp.AVG)
        avg_s_loss, avg_d_loss, avg_skip_u = metrics_t[0].item(), metrics_t[1].item(), metrics_t[2].item()

        if rank == 0:
            skip_str = f" mean_u={avg_skip_u:.3f}" if step_skip_cnt > 0 else ""
            drift_str = f" drift_loss={avg_d_loss:.5f} d_grad={drift_grad:.3f}" if use_antidrift else ""
            dt_s = time.time() - t_step
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"[Stage2 upd {update_idx:3d}/{total_updates}] s_loss={avg_s_loss:.5f} s_grad={float(student_grad):.3f}"
                f"{drift_str}{skip_str} step_t={dt_s:.1f}s peak_mem={mem_gb:.1f}GB "
                f"elapsed={time.time()-t_start:.0f}s",
                flush=True,
            )
            log_history.append(
                {
                    "update": update_idx,
                    "student_loss": avg_s_loss,
                    "drift_loss": avg_d_loss,
                    "student_grad": float(student_grad),
                    "drift_grad": drift_grad,
                    "step_s": dt_s,
                }
            )

        save_every = int(cfg.stage2_sf.save_every)
        if rank == 0 and (update_idx % save_every == 0 or update_idx == total_updates):
            ckpt_name = "stage2_final.pt" if update_idx == total_updates else f"stage2_step{update_idx:03d}.pt"
            torch.save(
                {
                    "update": update_idx,
                    "backbone_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in raw_student.backbone.model.state_dict().items()},
                    "policy_head_state_dict": {k: v.float().cpu() for k, v in raw_student.policy_head.state_dict().items()},
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "guidance_mode": guidance_mode,
                    "gamma_scale": gamma_scale,
                    "drift_updates_n": drift_n,
                },
                str(out_dir / ckpt_name),
            )
            with open(out_dir / "train_log.json", "w") as f:
                json.dump(log_history, f, indent=2)
            if update_idx in (save_every, total_updates):
                render_preview_samples(raw_student, preview_embeds, wan_dir, out_dir, f"step{update_idx:03d}", device)
        if dist.is_initialized():
            dist.barrier()

    if rank == 0:
        print(f"=== Stage 2 COMPLETE! Saved to {out_dir / 'stage2_final.pt'} ===", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
