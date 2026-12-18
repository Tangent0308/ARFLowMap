"""Experiment 1: Cross-case quantitative verification + 4-NFE causal step swap + Stage 2 trajectory.

Tests our 3 mechanistic hypotheses across 4 real 5s VBench cases (seed=0):
  - Clean Static  : Case 1 (A tranquil tableau of alley)
  - Clean Dynamic : Case 3b (a person swimming in ocean)
  - Specky Bad 1  : Case 3c (A person is shooting goal (soccer))
  - Specky Bad 2  : frisbee (A person is catching or throwing frisbee)

Outputs:
  - Quantitative table of per-chunk temp_diff ratio, spatial HF ratio, and real Stage-0 skip_u stats
  - diagnostics/exp1_step_swap_soccer_frisbee.png (6-way 4-NFE step swap causal test)
  - diagnostics/exp1_stage2_trajectory_soccer.png (step 0 -> 16 -> 32 -> 48 -> 64 evolution)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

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

from ar_flowmap.models.causal_wan_hooks import (
    CausalWanFlowWrapper,
    allocate_crossattn_cache,
    allocate_kv_cache,
    load_causal_wan_model,
)
from ar_flowmap.models.piflow_policy import PiFlowStudent
from ar_flowmap.models.uncertainty_head import UncertaintyHead, UncertaintyNormalizer
from ar_flowmap.utils.data import (
    decode_latents_to_uint8,
    encode_prompts,
    load_wan_text_encoder,
    load_wan_vae,
)


def load_piflow_student(ckpt_path: Path, wan_dir: Path, cfg, device: torch.device) -> PiFlowStudent:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    m = load_causal_wan_model(wan_dir, ckpt_path=None, num_frame_per_block=int(cfg.model.chunk_frames), dtype=torch.bfloat16)
    m.load_state_dict(ck["backbone_state_dict"], strict=True)
    m.to(device).eval().requires_grad_(False)
    st = PiFlowStudent(
        CausalWanFlowWrapper(m),
        num_intervals=int(cfg.model.num_intervals),
        shift=float(cfg.model.timestep_shift),
    ).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    st.policy_head.load_state_dict(ck["policy_head_state_dict"], strict=True)
    return st


@torch.no_grad()
def sample_hybrid_5s(
    s1: PiFlowStudent,
    s2: PiFlowStudent,
    step_plan: List[str],  # length 4, each "s1" or "s2"
    pos_emb: torch.Tensor,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    kv1 = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca1 = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
    kv2 = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca2 = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 21, 16, 60, 104), generator=gen, device=device, dtype=torch.float32)

    taus = s2.taus
    k_total = s2.num_intervals
    stride = k_total // 4
    chunks = []
    use_s1 = "s1" in step_plan
    use_s2 = "s2" in step_plan

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for c in range(7):
            f0 = c * 3
            x = noise[:, f0 : f0 + 3].clone()
            for s_idx, which in enumerate(step_plan):
                gb = k_total - s_idx * stride
                ga = gb - stride
                st, kv, ca = (s1, kv1, ca1) if which == "s1" else (s2, kv2, ca2)
                x_tok, e_head, grid_sizes = st.forward_pre_head_chunk(
                    x, taus[gb].expand(1), pos_emb, kv, ca, current_start_frame=f0
                )
                dx = st.policy_head.integrate_delta_x(
                    x_tok, e_head, grid_sizes,
                    start_idx=torch.tensor([gb], device=device, dtype=torch.long),
                    end_idx=torch.tensor([ga], device=device, dtype=torch.long),
                    end_fraction=1.0,
                )
                x = x - dx
            chunks.append(x.float())
            if c < 6:
                if use_s1:
                    s1.backbone.cache_clean_chunk(x, pos_emb, kv1, ca1, current_start_frame=f0)
                if use_s2:
                    s2.backbone.cache_clean_chunk(x, pos_emb, kv2, ca2, current_start_frame=f0)

    return torch.cat(chunks, dim=1).cpu()


def lap_energy(z_bfchw: torch.Tensor) -> torch.Tensor:
    b, f, c, h, w = z_bfchw.shape
    flat = z_bfchw.reshape(b * f * c, 1, h, w)
    k = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3) / 4.0
    lap = F.conv2d(flat, k, padding=1).reshape(b, f, c, h, w)
    return lap.pow(2)


def main():
    device = torch.device("cuda:0")
    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load extended prompts for the 4 target cases
    short_p = (PROJECT_ROOT / "third_party/Self-Forcing/prompts/vbench/all_dimension.txt").read_text().splitlines()
    ext_p = (PROJECT_ROOT / "third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt").read_text().splitlines()
    case_specs = [
        ("Case1_alley (clean static)", "A tranquil tableau of alley"),
        ("Case3b_swim (clean dynamic)", "a person swimming in ocean"),
        ("Case3c_soccer (specky)", "A person is shooting goal (soccer)"),
        ("Frisbee (specky)", "A person is catching or throwing frisbee"),
    ]
    prompt_texts = [ext_p[short_p.index(sp)] for _, sp in case_specs]

    text_enc, tokenizer = load_wan_text_encoder(wan_dir, device=device)
    embeds = [encode_prompts([pt], text_enc, tokenizer, device=device) for pt in prompt_texts]
    del text_enc, tokenizer
    torch.cuda.empty_cache()

    s1_ckpt = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt"
    s2_dir = PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5"
    s2_ckpt = s2_dir / "stage2_final.pt"

    s1 = load_piflow_student(s1_ckpt, wan_dir, cfg, device)
    s2 = load_piflow_student(s2_ckpt, wan_dir, cfg, device)

    # === PART 1: Cross-case metrics (temp_diff & spatial HF across 4 cases) ===
    print("\n=== PART 1: Cross-Case Quantitative Comparison (Stage 1 vs Stage 2, seed=0) ===", flush=True)
    z_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for (tag, _), emb in zip(case_specs, embeds):
        z1 = sample_hybrid_5s(s1, s2, ["s1", "s1", "s1", "s1"], emb, seed=0, device=device)
        z2 = sample_hybrid_5s(s1, s2, ["s2", "s2", "s2", "s2"], emb, seed=0, device=device)
        z_cache[tag] = (z1, z2)

        # Compute Chunk 0-1 vs Chunk 5-6 temp_diff and spatial HF
        td1_early = (z1[:, 1:6] - z1[:, 0:5]).pow(2).mean().item()
        td1_late = (z1[:, 16:21] - z1[:, 15:20]).pow(2).mean().item()
        td2_late = (z2[:, 16:21] - z2[:, 15:20]).pow(2).mean().item()

        hf1_late = lap_energy(z1[:, 15:21]).mean().item()
        hf2_late = lap_energy(z2[:, 15:21]).mean().item()
        # Check max|z| on Chunk 5-6
        m1 = z1[:, 15:21].abs().max().item()
        m2 = z2[:, 15:21].abs().max().item()
        print(
            f"  {tag:30s} | S1_td_decay(late/early)={td1_late/td1_early:.2f} | "
            f"late_td S1={td1_late:.4f} S2={td2_late:.4f} (S2/S1={td2_late/td1_late:.2f}x) | "
            f"late_HF S2/S1={hf2_late/hf1_late:.2f}x | max|z| S1={m1:.2f} S2={m2:.2f}",
            flush=True,
        )

    # === PART 2: 4-NFE Causal Step Swap on Case 3c (soccer) & Frisbee ===
    print("\n=== PART 2: 4-NFE Step-by-Step Causal Swap (Which NFE step creates the specks?) ===", flush=True)
    plans = [
        ("Pure S1\n[S1,S1,S1,S1]", ["s1", "s1", "s1", "s1"]),
        ("Pure S2\n[S2,S2,S2,S2]", ["s2", "s2", "s2", "s2"]),
        ("High3 S2 + Low1 S1\n[S2,S2,S2,S1]", ["s2", "s2", "s2", "s1"]),
        ("High2 S2 + Low2 S1\n[S2,S2,S1,S1]", ["s2", "s2", "s1", "s1"]),
        ("High2 S1 + Low2 S2\n[S1,S1,S2,S2]", ["s1", "s1", "s2", "s2"]),
        ("High3 S1 + Low1 S2\n[S1,S1,S1,S2]", ["s1", "s1", "s1", "s2"]),
    ]
    swap_latents: Dict[str, List[Tuple[str, torch.Tensor]]] = {}
    for idx_case in [2, 3]:  # soccer, frisbee
        tag = case_specs[idx_case][0]
        emb = embeds[idx_case]
        swap_latents[tag] = []
        for pname, pl in plans:
            z_sw = sample_hybrid_5s(s1, s2, pl, emb, seed=0, device=device)
            td_late = (z_sw[:, 16:21] - z_sw[:, 15:20]).pow(2).mean().item()
            hf_bot = lap_energy(z_sw[:, 18:21, :, 40:58, :]).mean().item()
            print(f"  [{tag[:13]}] {pname.replace(chr(10),' '):36s} | late_td={td_late:.4f} | bot_HF={hf_bot:.4f}", flush=True)
            swap_latents[tag].append((pname, z_sw))

    # Free s1, s2 before loading intermediate checkpoints & Teacher+UncertaintyHead
    del s1, s2
    torch.cuda.empty_cache()

    # === PART 3: Stage 2 Training Trajectory (step 16, 32, 48) on Case 3c soccer ===
    print("\n=== PART 3: Stage 2 Training Trajectory (step 0 -> 16 -> 32 -> 48 -> 64) on Soccer ===", flush=True)
    traj_latents = [("Step 0 (Stage 1)", z_cache[case_specs[2][0]][0])]
    for stp in [16, 32, 48]:
        ckpt_p = s2_dir / f"stage2_step{stp:03d}.pt"
        st_tmp = load_piflow_student(ckpt_p, wan_dir, cfg, device)
        z_t = sample_hybrid_5s(st_tmp, st_tmp, ["s2", "s2", "s2", "s2"], embeds[2], seed=0, device=device)
        td_late = (z_t[:, 16:21] - z_t[:, 15:20]).pow(2).mean().item()
        hf_bot = lap_energy(z_t[:, 18:21, :, 40:58, :]).mean().item()
        print(f"  Step {stp:2d} | late_td={td_late:.4f} | grass_HF={hf_bot:.4f}", flush=True)
        traj_latents.append((f"Stage 2 Step {stp}", z_t))
        del st_tmp
        torch.cuda.empty_cache()
    traj_latents.append(("Step 64 (Stage 2 Final)", z_cache[case_specs[2][0]][1]))

    # === PART 4: Measure real Stage-0 skip_u on Chunk 6 across all 4 cases ===
    print("\n=== PART 4: Real Stage-0 UncertaintyHead skip_u on Chunk 6 (sigma=0.7 & 0.3) ===", flush=True)
    teacher_m = load_causal_wan_model(
        wan_dir, ckpt_path=PROJECT_ROOT / cfg.paths.teacher_ckpt,
        num_frame_per_block=int(cfg.model.chunk_frames), dtype=torch.bfloat16,
    ).to(device).eval().requires_grad_(False)
    teacher = CausalWanFlowWrapper(teacher_m)
    unc_ck = torch.load(
        str(PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"),
        map_location="cpu", weights_only=True,
    )
    u_head = UncertaintyHead(dim=1536, num_heads=12).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    u_head.load_state_dict(unc_ck["head_state_dict"])
    u_norm = UncertaintyNormalizer(num_chunks=7, num_noise_levels=64).to(device=device)
    u_norm.load_stats(unc_ck["normalizer_stats"])

    kv_t = allocate_kv_cache(1, device=device, dtype=torch.bfloat16)
    ca_t = allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    for (tag, _), emb in zip(case_specs, embeds):
        _, z2 = z_cache[tag]
        z2_gpu = z2.to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            teacher.cache_clean_video_prefix(z2_gpu, emb, kv_t, ca_t, num_chunks_to_cache=6)
            for sig_val in [0.70, 0.30]:
                gen_u = torch.Generator(device=device).manual_seed(123)
                eps = torch.randn((1, 3, 16, 60, 104), generator=gen_u, device=device, dtype=torch.float32)
                x_c6 = (1.0 - sig_val) * z2_gpu[:, 18:21] + sig_val * eps
                sig_t = torch.tensor([sig_val], device=device, dtype=torch.float32)
                _, feat = teacher.forward_chunk_readonly_kv(
                    x_c6, sig_t, emb, kv_t, ca_t, current_start_frame=18, return_block_idx=10
                )
                u_hat = u_head(feat, num_frames=3, sigma=sig_t)
                skip_u = u_norm.compute_skip_weights(
                    u_hat,
                    chunk_indices=torch.tensor(6, device=device, dtype=torch.long),
                    sigma=sig_t,
                ).float().view(3, 30, 52)
                print(
                    f"  {tag:30s} (sig={sig_val:.2f}) | mean_u={skip_u.mean():.3f} q90={torch.quantile(skip_u, 0.9):.3f} "
                    f"max_u={skip_u.max():.3f} | >1.0:{100*(skip_u>1.0).float().mean():.1f}% >1.5:{100*(skip_u>1.5).float().mean():.1f}%",
                    flush=True,
                )
    del teacher, teacher_m, u_head, u_norm, kv_t, ca_t
    torch.cuda.empty_cache()

    # === Decode visual figures with VAE ===
    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)

    # Figure 1: 4-NFE Causal Step Swap (2 rows = soccer & frisbee, 6 cols = plans) at t=4.5s (fi=72)
    fig, axes = plt.subplots(2, 6, figsize=(24, 6.2), dpi=130)
    for row_i, idx_case in enumerate([2, 3]):
        tag = case_specs[idx_case][0]
        for col_i, (pname, z_sw) in enumerate(swap_latents[tag]):
            rgb = decode_latents_to_uint8(z_sw, vae, vae_scale)[0, 72].numpy()
            axes[row_i, col_i].imshow(rgb)
            if row_i == 0:
                axes[row_i, col_i].set_title(pname, fontsize=10)
            if col_i == 0:
                axes[row_i, col_i].set_ylabel(tag.split()[0], fontsize=10)
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])
    plt.suptitle("Experiment 1: 4-NFE Causal Step Swap at t=4.5s (Steps: 128->96, 96->64, 64->32, 32->0)", fontsize=13, y=0.99)
    plt.tight_layout()
    plt.savefig(out_dir / "exp1_step_swap_soccer_frisbee.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Stage 2 Training Trajectory (step 0 -> 16 -> 32 -> 48 -> 64) on Case 3c soccer at t=4.5s
    fig2, axes2 = plt.subplots(1, 5, figsize=(22, 3.6), dpi=130)
    for col_i, (lbl, z_t) in enumerate(traj_latents):
        rgb = decode_latents_to_uint8(z_t, vae, vae_scale)[0, 72].numpy()
        axes2[col_i].imshow(rgb)
        td_late = (z_t[:, 16:21] - z_t[:, 15:20]).pow(2).mean().item()
        axes2[col_i].set_title(f"{lbl}\nlate_td={td_late:.4f}", fontsize=10)
        axes2[col_i].axis("off")
    plt.suptitle("Experiment 1: Case 3c Soccer (t=4.5s) across Stage 2 Training Steps (0 -> 16 -> 32 -> 48 -> 64)", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "exp1_stage2_trajectory_soccer.png", bbox_inches="tight")
    plt.close(fig2)
    print("[OK] Saved exp1_step_swap_soccer_frisbee.png and exp1_stage2_trajectory_soccer.png", flush=True)


if __name__ == "__main__":
    main()
