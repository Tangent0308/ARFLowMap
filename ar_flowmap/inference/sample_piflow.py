"""Distributed 8-GPU 5s video generation for:
  - pi-Flow 4-NFE student checkpoints (Stage 1 or Stage 2)
  - MeanFlow 4-NFE deterministic student checkpoints (Stage 1 or Stage 2)
  - Causal Forcing 4-NFE DMD official baseline (chunkwise/causal_forcing.pt)
  - Causal Forcing 32x2 AR Teacher (chunkwise/ar_diffusion.pt)

Outputs standard VBench naming: `{prompt}-{seed}.mp4` (compatible with VBench & eval_diversity.py).
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import os
import sys
import time
from pathlib import Path
from typing import List

import imageio
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
    reset_crossattn_cache,
    reset_kv_cache,
)
from ar_flowmap.models.meanflow_policy import MeanFlowStudent
from ar_flowmap.models.piflow_policy import PiFlowStudent
from ar_flowmap.utils.data import (
    PromptListDataset,
    decode_latents_to_uint8,
    encode_prompts,
    get_or_create_negative_embed,
    load_wan_text_encoder,
    load_wan_vae,
)
from ar_flowmap.utils.sdpa_patch import make_shifted_grid, warp_t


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


@torch.no_grad()
def sample_dmd_4nfe(
    model: CausalWanFlowWrapper,
    pos_embed: torch.Tensor,
    kv_cache,
    ca_cache,
    seed: int,
    shift: float = 5.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Standard 4-step re-noising Self-Forcing / Causal-Forcing DMD inference (shift=5, steps=[1000,750,500,250])."""
    reset_kv_cache(kv_cache)
    reset_crossattn_cache(ca_cache)
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 21, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)

    u_steps = [1.0, 0.75, 0.50, 0.25]
    sigmas = [float(warp_t(u, shift=shift)) for u in u_steps]

    chunks = []
    for c in range(7):
        f0 = c * 3
        x = noise[:, f0 : f0 + 3].clone()
        for k, sig in enumerate(sigmas):
            sig_t = torch.tensor([sig], device=device, dtype=torch.float32)
            v = model.forward_chunk_readonly_kv(x, sig_t, pos_embed, kv_cache, ca_cache, current_start_frame=f0).float()
            x0_pred = x - sig * v
            if k < len(sigmas) - 1:
                nxt_sig = sigmas[k + 1]
                eps = torch.randn(x0_pred.shape, generator=gen, device=device, dtype=torch.float32)
                x = (1.0 - nxt_sig) * x0_pred + nxt_sig * eps
            else:
                x = x0_pred
        chunks.append(x)
        if c < 6:
            model.cache_clean_chunk(x, pos_embed, kv_cache, ca_cache, current_start_frame=f0)
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def sample_teacher_euler(
    model: CausalWanFlowWrapper,
    pos_embed: torch.Tensor,
    neg_embed: torch.Tensor,
    kv_pos,
    ca_pos,
    kv_neg,
    ca_neg,
    seed: int,
    num_steps: int = 32,
    shift: float = 6.0,
    guidance_scale: float = 5.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    reset_kv_cache(kv_pos)
    reset_crossattn_cache(ca_pos)
    reset_kv_cache(kv_neg)
    reset_crossattn_cache(ca_neg)
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 21, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)
    sigmas = torch.flip(make_shifted_grid(num_steps, shift=shift, device=device, dtype=torch.float32), dims=[0])

    chunks = []
    for c in range(7):
        f0 = c * 3
        x = noise[:, f0 : f0 + 3].clone()
        for k in range(num_steps):
            dt = sigmas[k] - sigmas[k + 1]
            sig_t = sigmas[k].view(1)
            vp = model.forward_chunk_readonly_kv(x, sig_t, pos_embed, kv_pos, ca_pos, current_start_frame=f0).float()
            vn = model.forward_chunk_readonly_kv(x, sig_t, neg_embed, kv_neg, ca_neg, current_start_frame=f0).float()
            x = x - dt * (vn + guidance_scale * (vp - vn))
        chunks.append(x)
        if c < 6:
            model.cache_clean_chunk(x, pos_embed, kv_pos, ca_pos, current_start_frame=f0)
            model.cache_clean_chunk(x, neg_embed, kv_neg, ca_neg, current_start_frame=f0)
    return torch.cat(chunks, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/p0_causal_forcing_piflow.yaml")
    parser.add_argument("--mode", type=str, required=True, choices=["piflow", "meanflow", "dmd", "teacher"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--vbench_names_file", type=str, default=None, help="Optional original short VBench prompt names matching prompt_file lines")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--num_steps", type=int, default=4)
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_dist()
    cfg = OmegaConf.load(str(resolve_path(args.config)))
    wan_dir = resolve_path(cfg.paths.wan_base_dir)
    out_dir = resolve_path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    prompts = PromptListDataset(resolve_path(args.prompt_file), max_prompts=args.max_prompts).prompts
    if args.vbench_names_file:
        names = PromptListDataset(resolve_path(args.vbench_names_file), max_prompts=args.max_prompts).prompts
        assert len(names) == len(prompts), f"names ({len(names)}) != prompts ({len(prompts)})"
    else:
        names = prompts

    # Build full (prompt_idx, seed) task list and shard across ranks
    tasks = [(pi, sd) for pi in range(len(prompts)) for sd in args.seeds]
    my_tasks = tasks[rank::world_size]
    if rank == 0:
        print(f"[Sample {args.mode}] {len(prompts)} prompts x {len(args.seeds)} seeds = {len(tasks)} videos ({len(my_tasks)}/rank)", flush=True)

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device=device)
    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)

    chunk_frames = int(cfg.model.chunk_frames)
    shift = float(cfg.model.timestep_shift)

    if args.mode == "piflow":
        ckpt = torch.load(str(resolve_path(args.ckpt)), map_location="cpu", weights_only=True)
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
    elif args.mode == "meanflow":
        ckpt = torch.load(str(resolve_path(args.ckpt)), map_location="cpu", weights_only=True)
        m = load_causal_wan_model(wan_dir, ckpt_path=None, num_frame_per_block=chunk_frames, dtype=torch.bfloat16)
        m.load_state_dict(ckpt["backbone_state_dict"], strict=True)
        m.to(device).eval().requires_grad_(False)
        cond_mode = str(ckpt.get("cond_mode", "delta"))
        mf_shift = float(ckpt.get("shift", shift))
        student = MeanFlowStudent(
            CausalWanFlowWrapper(m),
            shift=mf_shift,
            cond_mode=cond_mode,
        ).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        student.r_time_embed.load_state_dict(ckpt["r_time_embed_state_dict"], strict=True)
        kv = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
        ca = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
    else:
        m = load_causal_wan_model(wan_dir, ckpt_path=resolve_path(args.ckpt), num_frame_per_block=chunk_frames, dtype=torch.bfloat16)
        m.to(device).eval().requires_grad_(False)
        wrapper = CausalWanFlowWrapper(m)
        kv = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
        ca = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
        if args.mode == "teacher":
            neg_cache = resolve_path(cfg.paths.neg_embed_cache)
            if rank == 0:
                get_or_create_negative_embed(neg_cache, wan_dir, device=device)
            if dist.is_initialized():
                dist.barrier()
            neg_emb = torch.load(str(neg_cache), map_location="cpu", weights_only=True).to(device=device, dtype=torch.bfloat16)
            kv_neg = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
            ca_neg = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    # Cache prompt embeddings per unique prompt index handled by this rank
    emb_cache = {}
    t0 = time.time()
    done = 0

    for pi, sd in my_tasks:
        # VBench standard filename format: `{short_prompt}-{seed}.mp4`
        safe_name = names[pi].replace("/", "_")[:180]
        out_mp4 = out_dir / f"{safe_name}-{sd}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 1024:
            done += 1
            continue

        if pi not in emb_cache:
            emb_cache[pi] = encode_prompts([prompts[pi]], text_enc, tokenizer, device=device)
        pos_emb = emb_cache[pi]

        if args.mode in ("piflow", "meanflow"):
            gen = torch.Generator(device=device).manual_seed(sd)
            noise = torch.randn((1, 21, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lat = student.sample_video(noise, pos_emb, kv, ca, num_steps=args.num_steps)
        elif args.mode == "dmd":
            lat = sample_dmd_4nfe(wrapper, pos_emb, kv, ca, seed=sd, shift=5.0, device=device)
        else:
            lat = sample_teacher_euler(
                wrapper, pos_emb, neg_emb, kv, ca, kv_neg, ca_neg,
                seed=sd, num_steps=32, shift=6.0, guidance_scale=5.0, device=device
            )

        vid = decode_latents_to_uint8(lat, vae, vae_scale)[0].numpy()
        imageio.mimsave(str(out_mp4), vid, fps=16)
        done += 1
        if rank == 0 and (done % 10 == 0 or done == len(my_tasks)):
            print(f"[Sample {args.mode}] rank0 {done}/{len(my_tasks)} elapsed={time.time()-t0:.1f}s", flush=True)

    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print(f"=== Sampling COMPLETE: {out_dir} (total {time.time()-t0:.1f}s) ===", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
