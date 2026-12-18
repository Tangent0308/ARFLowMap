"""Distributed 8-GPU 30s long-video generation using Deep Forcing KV-cache management
(Deep Sink + Participative Compression, Yi et al. arXiv:2512.05081, local_attn_size=21, sink_size=10,
budget=16, recent=4, num_output_frames=126 latent frames = 42 chunks ~ 31s -> 16 clips of ~2s).

Supports our 4-NFE pi-Flow checkpoints, 4-NFE MeanFlow checkpoints, and official Causal Forcing 4-NFE DMD baseline.
"""

from __future__ import annotations

import argparse
import json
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
DEEP_FORCING_ROOT = PROJECT_ROOT / "third_party" / "DeepForcing"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# Put DeepForcing BEFORE Causal-Forcing so wan.modules.causal_model resolves to DeepForcing's PC+DS version
if str(DEEP_FORCING_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEP_FORCING_ROOT))

from ar_flowmap.utils.sdpa_patch import sdpa_flash_attention_fallback, warp_t

import wan.modules.attention as df_attn
import wan.modules.model as df_model

if not (df_attn.FLASH_ATTN_2_AVAILABLE or df_attn.FLASH_ATTN_3_AVAILABLE):
    df_attn.flash_attention = sdpa_flash_attention_fallback
    df_attn.attention = sdpa_flash_attention_fallback
    df_model.flash_attention = sdpa_flash_attention_fallback

from wan.modules.causal_model import CausalWanModel as DeepForcingCausalWanModel
from wan.modules.model import sinusoidal_embedding_1d

from ar_flowmap.models.causal_wan_hooks import (
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_state_dict,
    reset_crossattn_cache,
    reset_kv_cache,
)
from ar_flowmap.models.meanflow_policy import TargetTimeEmbedding
from ar_flowmap.models.piflow_policy import DiscreteVelocityHead
from ar_flowmap.utils.data import (
    PromptListDataset,
    decode_latents_to_uint8,
    encode_prompts,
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


def build_deepforcing_model(
    wan_base_dir: Path,
    local_attn_size: int = 21,
    sink_size: int = 10,
    budget: int = 16,
    recent: int = 4,
    num_frame_per_block: int = 3,
) -> DeepForcingCausalWanModel:
    with open(wan_base_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    init_kwargs = {k: v for k, v in cfg.items() if not k.startswith("_")}
    init_kwargs["local_attn_size"] = local_attn_size
    init_kwargs["sink_size"] = sink_size
    init_kwargs["PC_capacity"] = 1560 * budget
    init_kwargs["PC_window"] = 1560 * recent
    model = DeepForcingCausalWanModel(**init_kwargs)
    model.num_frame_per_block = num_frame_per_block
    model.independent_first_frame = False
    return model


@torch.no_grad()
def forward_deepforcing_chunk(
    model: DeepForcingCausalWanModel,
    x_bfchw: torch.Tensor,
    sigma_val: float,
    prompt_embeds: torch.Tensor,
    kv_cache,
    ca_cache,
    current_start_frame: int,
    policy_head: DiscreteVelocityHead | None = None,
    step_grid_b: int = 128,
    step_grid_a: int = 96,
    r_time_embed: TargetTimeEmbedding | None = None,
    sigma_r_val: float | None = None,
):
    """Run DeepForcing CausalWanModel._forward_inference on one chunk [1, 3, 16, 60, 104].

    When `policy_head` is provided, computes the closed-form pi-Flow delta_x from step_grid_b -> step_grid_a.
    When `r_time_embed` and `sigma_r_val` are provided, injects MeanFlow target-time conditioning and returns u_theta.
    When both are None, runs standard CausalHead and returns flow_pred [1, 3, 16, 60, 104].
    """
    device = model.patch_embedding.weight.device
    dtype = model.patch_embedding.weight.dtype
    if model.freqs.device != device:
        model.freqs = model.freqs.to(device)

    b, f_c = x_bfchw.shape[:2]
    x_bcfhw = x_bfchw.permute(0, 2, 1, 3, 4).to(device=device, dtype=dtype)
    t = torch.full((b, f_c), sigma_val * 1000.0, device=device, dtype=torch.float32)

    x_patch = model.patch_embedding(x_bcfhw)
    grid_sizes = torch.tensor(x_patch.shape[2:], dtype=torch.long).unsqueeze(0).expand(b, -1).contiguous()
    x_tok = x_patch.flatten(2).transpose(1, 2).contiguous()
    seq_lens = torch.full((b,), x_tok.size(1), dtype=torch.long)

    e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, t.flatten()).type_as(x_tok))
    if r_time_embed is not None and sigma_r_val is not None:
        s_t = torch.full((b,), sigma_val, device=device, dtype=torch.float32)
        r_t = torch.full((b,), sigma_r_val, device=device, dtype=torch.float32)
        e = e + r_time_embed(s_t, r_t, num_frames=f_c, dtype=e.dtype)
    e0 = model.time_projection(e).unflatten(1, (6, model.dim)).unflatten(0, (b, f_c))

    pe = prompt_embeds.to(device=device, dtype=dtype)
    if pe.shape[1] < model.text_len:
        pe = torch.cat([pe, pe.new_zeros(pe.shape[0], model.text_len - pe.shape[1], pe.shape[2])], dim=1)
    context = model.text_embedding(pe)

    current_start = current_start_frame * 1560
    for block_idx, block in enumerate(model.blocks):
        x_tok = block(
            x_tok,
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=model.freqs,
            context=context,
            context_lens=None,
            block_mask=None,
            kv_cache=kv_cache[block_idx],
            crossattn_cache=ca_cache[block_idx],
            current_start=current_start,
            cache_start=current_start,
        )

    e_head = e.unflatten(0, (b, f_c)).unsqueeze(2)
    if policy_head is not None:
        start_t = torch.full((b,), step_grid_b, device=device, dtype=torch.long)
        end_t = torch.full((b,), step_grid_a, device=device, dtype=torch.long)
        return policy_head.integrate_delta_x(x_tok, e_head, grid_sizes, start_t, end_t, end_fraction=1.0)
    else:
        x_out = model.head(x_tok, e_head).flatten(1, 2)
        out = torch.stack(model.unpatchify(x_out, grid_sizes), dim=0)
        return out.permute(0, 2, 1, 3, 4).contiguous().float()


@torch.no_grad()
def sample_30s_video(
    model: DeepForcingCausalWanModel,
    pos_embed: torch.Tensor,
    mode: str,
    policy_head: DiscreteVelocityHead | None,
    seed: int,
    num_latent_frames: int = 126,
    chunk_frames: int = 3,
    local_attn_size: int = 21,
    num_steps: int = 4,
    r_time_embed: TargetTimeEmbedding | None = None,
    shift: float = 6.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    kv = allocate_kv_cache(1, num_blocks=30, max_seq_len=local_attn_size * 1560, device=device, dtype=torch.bfloat16)
    ca = allocate_crossattn_cache(1, num_blocks=30, device=device, dtype=torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, num_latent_frames, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)

    num_chunks = num_latent_frames // chunk_frames
    chunks = []

    if mode == "piflow":
        assert policy_head is not None
        k_total = policy_head.num_intervals
        stride = k_total // num_steps
        taus = policy_head.taus
        for c in range(num_chunks):
            f0 = c * chunk_frames
            x = noise[:, f0 : f0 + chunk_frames].clone()
            for s_idx in range(num_steps):
                gb = k_total - s_idx * stride
                ga = gb - stride
                dx = forward_deepforcing_chunk(
                    model, x, float(taus[gb].item()), pos_embed, kv, ca, f0,
                    policy_head=policy_head, step_grid_b=gb, step_grid_a=ga,
                )
                x = x - dx
            chunks.append(x)
            # Update clean KV cache at t=0
            forward_deepforcing_chunk(model, x, 0.0, pos_embed, kv, ca, f0, policy_head=None)
    elif mode == "meanflow":
        assert r_time_embed is not None
        u_grid = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
        sigmas = warp_t(u_grid, shift=shift)
        for c in range(num_chunks):
            f0 = c * chunk_frames
            x = noise[:, f0 : f0 + chunk_frames].clone()
            for s_idx in range(num_steps):
                s_val = float(sigmas[s_idx].item())
                r_val = float(sigmas[s_idx + 1].item())
                u_pred = forward_deepforcing_chunk(
                    model, x, s_val, pos_embed, kv, ca, f0,
                    r_time_embed=r_time_embed, sigma_r_val=r_val,
                )
                x = x - (s_val - r_val) * u_pred
            chunks.append(x)
            # Update clean KV cache at t=0 (consistent with MeanFlowStudent.sample_video)
            forward_deepforcing_chunk(model, x, 0.0, pos_embed, kv, ca, f0)
    else:
        # Causal Forcing 4-step DMD (shift=5)
        sigmas = [float(warp_t(u, shift=5.0)) for u in (1.0, 0.75, 0.50, 0.25)]
        for c in range(num_chunks):
            f0 = c * chunk_frames
            x = noise[:, f0 : f0 + chunk_frames].clone()
            for k, sig in enumerate(sigmas):
                v = forward_deepforcing_chunk(model, x, sig, pos_embed, kv, ca, f0, policy_head=None)
                x0 = x - sig * v
                if k < len(sigmas) - 1:
                    nxt = sigmas[k + 1]
                    eps = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
                    x = (1.0 - nxt) * x0 + nxt * eps
                else:
                    x = x0
            chunks.append(x)
            forward_deepforcing_chunk(model, x, 0.0, pos_embed, kv, ca, f0, policy_head=None)

    return torch.cat(chunks, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/p0_causal_forcing_piflow.yaml")
    parser.add_argument("--mode", type=str, required=True, choices=["piflow", "meanflow", "dmd"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, default="third_party/DeepForcing/prompts/MovieGenVideoBench_extended.txt")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_prompts", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--num_latent_frames", type=int, default=126)
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_dist()
    cfg = OmegaConf.load(str(resolve_path(args.config)))
    wan_dir = resolve_path(cfg.paths.wan_base_dir)
    out_dir = resolve_path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    prompts = PromptListDataset(resolve_path(args.prompt_file), max_prompts=args.num_prompts).prompts
    tasks = [(pi, sd) for pi in range(len(prompts)) for sd in args.seeds]
    my_tasks = tasks[rank::world_size]
    if rank == 0:
        print(f"[Sample30s {args.mode}] {len(prompts)} prompts x {len(args.seeds)} seeds = {len(tasks)} videos ({len(my_tasks)}/rank)", flush=True)

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device=device)
    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)

    model = build_deepforcing_model(wan_dir, local_attn_size=21, sink_size=10, budget=16, recent=4, num_frame_per_block=3)
    policy_head = None
    r_time_embed = None
    mf_shift = float(cfg.model.timestep_shift)
    if args.mode == "piflow":
        ckpt = torch.load(str(resolve_path(args.ckpt)), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["backbone_state_dict"], strict=True)
        policy_head = DiscreteVelocityHead.from_causal_head(
            model.head, num_intervals=int(cfg.model.num_intervals), shift=mf_shift
        )
        policy_head.load_state_dict(ckpt["policy_head_state_dict"], strict=True)
        policy_head.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    elif args.mode == "meanflow":
        ckpt = torch.load(str(resolve_path(args.ckpt)), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["backbone_state_dict"], strict=True)
        cond_mode = str(ckpt.get("cond_mode", "delta"))
        mf_shift = float(ckpt.get("shift", mf_shift))
        r_time_embed = TargetTimeEmbedding(freq_dim=model.freq_dim, dim=model.dim, cond_mode=cond_mode)
        r_time_embed.load_state_dict(ckpt["r_time_embed_state_dict"], strict=True)
        r_time_embed.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    else:
        sd = load_causal_wan_state_dict(resolve_path(args.ckpt))
        model.load_state_dict(sd, strict=True)

    model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    emb_cache = {}
    t0 = time.time()
    done = 0
    for pi, sd in my_tasks:
        out_mp4 = out_dir / f"prompt_{pi:04d}-seed_{sd}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 1024:
            done += 1
            continue
        if pi not in emb_cache:
            emb_cache[pi] = encode_prompts([prompts[pi]], text_enc, tokenizer, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lat = sample_30s_video(
                model, emb_cache[pi], mode=args.mode, policy_head=policy_head,
                seed=sd, num_latent_frames=args.num_latent_frames,
                r_time_embed=r_time_embed, shift=mf_shift, device=device,
            )
        # Decode in chunks via VAE cached_decode to keep VRAM tiny for 126 latent frames
        vid = decode_latents_to_uint8(lat, vae, vae_scale)[0].numpy()
        imageio.mimsave(str(out_mp4), vid, fps=16)
        done += 1
        if rank == 0 and (done % 5 == 0 or done == len(my_tasks)):
            print(f"[Sample30s {args.mode}] rank0 {done}/{len(my_tasks)} elapsed={time.time()-t0:.1f}s", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
