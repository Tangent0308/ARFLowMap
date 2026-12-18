"""Multi-GPU parallel controlled causal experiments to directly test every hypothesis:
  --task teacher      (GPU 2): 32-step AR Teacher (CFG=5) on Case 1, 3b, 3c, 3d, Frisbee
                               -> separates 1.3B Teacher limits vs Stage 2 distillation artifacts
  --task prompt_swap  (GPU 3): Controlled prompt perturbations on Stage 2 (exact same seed=0):
                               (a) Soccer high-motion vs Soccer static prompt
                               (b) Pigeon plain blurred bg vs Pigeon dense forest bg (5s & 30s)
  --task 30s_waves    (GPU 4): 30s DeepForcing Pure S1 / Pure S2 / Hybrid on MovieGen #3 (Waves)
  --task 30s_snow     (GPU 5): 30s DeepForcing Pure S1 / Pure S2 / Hybrid on Case 6 (Mammoths)
  --task 30s_kv_ablat (GPU 6): 30s Case 7 (Pigeon) comparing DeepForcing PC (sink=10,budget=16)
                               vs Plain Sliding Window (sink=0, budget=21) vs Small Sink (sink=3, budget=21)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_FORCING_ROOT = PROJECT_ROOT / "third_party" / "DeepForcing"
CAUSAL_FORCING_ROOT = PROJECT_ROOT / "third_party" / "Causal-Forcing"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run_teacher_5s(device: torch.device):
    from ar_flowmap.inference.sample_piflow import sample_teacher_euler
    from ar_flowmap.models.causal_wan_hooks import (
        CausalWanFlowWrapper, allocate_crossattn_cache, allocate_kv_cache, load_causal_wan_model
    )
    from ar_flowmap.utils.data import decode_latents_to_uint8, encode_prompts, load_wan_text_encoder, load_wan_vae

    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"

    short_p = (PROJECT_ROOT / "third_party/Self-Forcing/prompts/vbench/all_dimension.txt").read_text().splitlines()
    ext_p = (PROJECT_ROOT / "third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt").read_text().splitlines()
    cases = [
        ("Case3b_swim", "a person swimming in ocean"),
        ("Case3c_soccer", "A person is shooting goal (soccer)"),
        ("Frisbee", "A person is catching or throwing frisbee"),
        ("Case3d_giraffe", "a giraffe bending down to drink water from a river"),
    ]
    prompts = [ext_p[short_p.index(sp)] for _, sp in cases]

    text_enc, tok = load_wan_text_encoder(wan_dir, device=device)
    embeds = [encode_prompts([p], text_enc, tok, device=device) for p in prompts]
    del text_enc, tok
    torch.cuda.empty_cache()

    neg_emb = torch.load(str(PROJECT_ROOT / cfg.paths.neg_embed_cache), map_location="cpu", weights_only=True).to(device, dtype=torch.bfloat16)
    m = load_causal_wan_model(wan_dir, ckpt_path=PROJECT_ROOT / cfg.paths.teacher_ckpt, num_frame_per_block=3, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
    wrapper = CausalWanFlowWrapper(m)
    kv_p, ca_p = allocate_kv_cache(1, device=device, dtype=torch.bfloat16), allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)
    kv_n, ca_n = allocate_kv_cache(1, device=device, dtype=torch.bfloat16), allocate_crossattn_cache(1, device=device, dtype=torch.bfloat16)

    lats = []
    for (tag, _), emb in zip(cases, embeds):
        lat = sample_teacher_euler(wrapper, emb, neg_emb, kv_p, ca_p, kv_n, ca_n, seed=0, num_steps=32, shift=6.0, guidance_scale=5.0, device=device).float().cpu()
        td_late = (lat[:, 16:21] - lat[:, 15:20]).pow(2).mean().item()
        print(f"[Teacher 32x2 CFG=5] {tag:16s} | max|z|={lat.abs().max():.2f} | late_td={td_late:.4f}", flush=True)
        lats.append((tag, lat))
    del wrapper, m, kv_p, ca_p, kv_n, ca_n
    torch.cuda.empty_cache()

    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)
    fig, axes = plt.subplots(len(lats), 3, figsize=(13, 3.0 * len(lats)), dpi=130)
    for ri, (tag, lat) in enumerate(lats):
        vid = decode_latents_to_uint8(lat, vae, vae_scale)[0].numpy()
        for ci, ts in enumerate([0.5, 2.5, 4.5]):
            axes[ri, ci].imshow(vid[int(round(ts * 16))])
            if ri == 0:
                axes[ri, ci].set_title(f"t = {ts:.1f}s")
            if ci == 0:
                axes[ri, ci].set_ylabel(tag, fontsize=10)
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
    plt.suptitle("Controlled Exp 3A: Raw 1.3B AR Teacher (32-step Euler, CFG=5, seed=0)", fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / "exp3a_teacher_32step.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved exp3a_teacher_32step.png", flush=True)


def run_prompt_swap(device: torch.device):
    from diagnostics.exp1_5s_mechanism_verify import lap_energy, load_piflow_student, sample_hybrid_5s
    from ar_flowmap.utils.data import decode_latents_to_uint8, encode_prompts, load_wan_text_encoder, load_wan_vae

    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"

    short_p = (PROJECT_ROOT / "third_party/Self-Forcing/prompts/vbench/all_dimension.txt").read_text().splitlines()
    ext_p = (PROJECT_ROOT / "third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt").read_text().splitlines()
    orig_soccer = ext_p[short_p.index("A person is shooting goal (soccer)")]
    orig_frisbee = ext_p[short_p.index("A person is catching or throwing frisbee")]

    pairs = [
        ("Soccer ORIG (high-motion)", orig_soccer),
        ("Soccer STATIC (calm stand)", "A tranquil, completely still tableau of a soccer player in a green jersey and a goalkeeper in a red jersey standing calmly on a smooth green grass field in front of a white goalpost. Static camera, calm atmosphere."),
        ("Frisbee ORIG (high-motion)", orig_frisbee),
        ("Frisbee STATIC (calm pose)", "A tranquil, completely still portrait of a person in a white t-shirt and black shorts standing calmly in a sunny park with green grass and trees. Static camera, peaceful atmosphere."),
        ("Soccer BUSY BG (cluttered)", "A soccer player in a vibrant green jersey is mid-kick, attempting to shoot a goal on a crowded urban street-soccer court surrounded by brick walls, graffiti, spectators, railings, and buildings. Close-up shot."),
    ]
    text_enc, tok = load_wan_text_encoder(wan_dir, device=device)
    embeds = [encode_prompts([p], text_enc, tok, device=device) for _, p in pairs]
    del text_enc, tok
    torch.cuda.empty_cache()

    s2 = load_piflow_student(PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt", wan_dir, cfg, device)
    lats = []
    for (tag, _), emb in zip(pairs, embeds):
        z = sample_hybrid_5s(s2, s2, ["s2", "s2", "s2", "s2"], emb, seed=0, device=device)
        td_late = (z[:, 16:21] - z[:, 15:20]).pow(2).mean().item()
        hf_bot = lap_energy(z[:, 18:21, :, 40:58, :]).mean().item()
        print(f"[PromptSwap Stage2] {tag:28s} | max|z|={z.abs().max():.2f} | late_td={td_late:.4f} | bot_HF={hf_bot:.4f}", flush=True)
        lats.append((tag, z, td_late, hf_bot))
    del s2
    torch.cuda.empty_cache()

    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)
    fig, axes = plt.subplots(len(lats), 3, figsize=(13, 2.8 * len(lats)), dpi=130)
    for ri, (tag, z, td, hf) in enumerate(lats):
        vid = decode_latents_to_uint8(z, vae, vae_scale)[0].numpy()
        for ci, ts in enumerate([0.5, 2.5, 4.5]):
            axes[ri, ci].imshow(vid[int(round(ts * 16))])
            if ri == 0:
                axes[ri, ci].set_title(f"t = {ts:.1f}s")
            if ci == 0:
                axes[ri, ci].set_ylabel(f"{tag}\ntd={td:.3f} hf={hf:.3f}", fontsize=8.5)
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
    plt.suptitle("Controlled Exp 3B: Prompt Perturbation on EXACT Same Stage 2 Checkpoint (seed=0)", fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / "exp3b_prompt_swap_stage2.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved exp3b_prompt_swap_stage2.png", flush=True)


def run_30s_hybrid_single(prompt_idx: int, tag: str, out_name: str, device: torch.device):
    sys.path.insert(0, str(DEEP_FORCING_ROOT))
    if str(CAUSAL_FORCING_ROOT) not in sys.path:
        sys.path.append(str(CAUSAL_FORCING_ROOT))
    import wan.modules.attention as df_attn
    import wan.modules.model as df_model
    from ar_flowmap.utils.sdpa_patch import sdpa_flash_attention_fallback
    df_attn.flash_attention = sdpa_flash_attention_fallback
    df_attn.attention = sdpa_flash_attention_fallback
    df_model.flash_attention = sdpa_flash_attention_fallback

    from diagnostics.exp2_30s_mechanism_verify import load_df_piflow, per_chunk_metrics, sample_30s_hybrid
    from ar_flowmap.utils.data import decode_latents_to_uint8, encode_prompts, load_wan_text_encoder, load_wan_vae

    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"
    prompts_30 = (PROJECT_ROOT / "third_party/DeepForcing/prompts/MovieGenVideoBench_extended.txt").read_text().splitlines()

    text_enc, tok = load_wan_text_encoder(wan_dir, device=device)
    emb = encode_prompts([prompts_30[prompt_idx]], text_enc, tok, device=device)
    del text_enc, tok
    torch.cuda.empty_cache()

    m1, h1 = load_df_piflow(PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt", wan_dir, cfg, device)
    m2, h2 = load_df_piflow(PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt", wan_dir, cfg, device)

    plans = [
        ("Pure S1 [S1,S1,S1,S1]", ["s1", "s1", "s1", "s1"]),
        ("Pure S2 [S2,S2,S2,S2]", ["s2", "s2", "s2", "s2"]),
        ("Hybrid [S2,S2,S2,S1]", ["s2", "s2", "s2", "s1"]),
        ("Hybrid [S2,S2,S1,S1]", ["s2", "s2", "s1", "s1"]),
    ]
    res = []
    for pname, pl in plans:
        z = sample_30s_hybrid(m1, h1, m2, h2, pl, emb, seed=0, device=device)
        mx, hf, td = per_chunk_metrics(z)
        print(f"[{tag}] {pname:22s} | max|z|={mx.max():.2f} | HF {hf[:6].mean():.3f}->{hf[30:].mean():.3f} | TD {td[:6].mean():.3f}->{td[30:].mean():.3f}", flush=True)
        res.append((pname, z))
    del m1, h1, m2, h2
    torch.cuda.empty_cache()

    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)
    fig, axes = plt.subplots(4, 4, figsize=(17, 10.5), dpi=130)
    for ri, (pname, z) in enumerate(res):
        vid = decode_latents_to_uint8(z, vae, vae_scale)[0].numpy()
        for ci, ts in enumerate([0.5, 10.0, 20.0, 30.0]):
            axes[ri, ci].imshow(vid[min(len(vid)-1, int(round(ts * 16)))])
            if ri == 0: axes[ri, ci].set_title(f"t = {ts:.1f}s")
            if ci == 0: axes[ri, ci].set_ylabel(pname, fontsize=9.5)
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
    plt.suptitle(f"Controlled Exp 3C: 30s DeepForcing Hybrid — {tag}", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / out_name, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_name}", flush=True)


def run_30s_kv_ablation(device: torch.device):
    """Test whether DeepForcing Participative Compression / large sink locks black bubbles into KV cache on Pigeon."""
    sys.path.insert(0, str(DEEP_FORCING_ROOT))
    if str(CAUSAL_FORCING_ROOT) not in sys.path:
        sys.path.append(str(CAUSAL_FORCING_ROOT))
    import wan.modules.attention as df_attn
    import wan.modules.model as df_model
    from ar_flowmap.utils.sdpa_patch import sdpa_flash_attention_fallback
    df_attn.flash_attention = sdpa_flash_attention_fallback
    df_attn.attention = sdpa_flash_attention_fallback
    df_model.flash_attention = sdpa_flash_attention_fallback

    from ar_flowmap.inference.sample_30s_deepforcing import build_deepforcing_model, sample_30s_video
    from ar_flowmap.models.piflow_policy import DiscreteVelocityHead
    from diagnostics.exp2_30s_mechanism_verify import per_chunk_metrics
    from ar_flowmap.utils.data import decode_latents_to_uint8, encode_prompts, load_wan_text_encoder, load_wan_vae

    cfg = OmegaConf.load(str(PROJECT_ROOT / "configs/p0_causal_forcing_piflow.yaml"))
    wan_dir = PROJECT_ROOT / cfg.paths.wan_base_dir
    out_dir = PROJECT_ROOT / "diagnostics"
    prompts_30 = (PROJECT_ROOT / "third_party/DeepForcing/prompts/MovieGenVideoBench_extended.txt").read_text().splitlines()

    text_enc, tok = load_wan_text_encoder(wan_dir, device=device)
    emb = encode_prompts([prompts_30[6]], text_enc, tok, device=device)  # Pigeon!
    del text_enc, tok
    torch.cuda.empty_cache()

    ck = torch.load(str(PROJECT_ROOT / "outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt"), map_location="cpu", weights_only=True)
    kv_configs = [
        ("Default DeepForcing\n(sink=10, PC budget=16, rec=4)", 21, 10, 16, 4),
        ("Small Sink + PC\n(sink=3, PC budget=16, rec=4)", 21, 3, 16, 4),
        ("NO PC (Plain Sliding)\n(sink=3, budget=21, rec=18)", 21, 3, 21, 18),
        ("NO Sink + NO PC\n(sink=0, budget=21, rec=21)", 21, 0, 21, 21),
    ]
    res = []
    for lbl, loc, snk, bud, rec in kv_configs:
        m = build_deepforcing_model(wan_dir, local_attn_size=loc, sink_size=snk, budget=bud, recent=rec, num_frame_per_block=3)
        m.load_state_dict(ck["backbone_state_dict"], strict=True)
        m = m.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        head = DiscreteVelocityHead(dim=m.dim, out_dim=m.out_dim, patch_size=m.patch_size, num_intervals=128, shift=6.0).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        head.load_state_dict(ck["policy_head_state_dict"], strict=True)
        z = sample_30s_video(m, emb, mode="piflow", policy_head=head, seed=0, local_attn_size=loc, device=device).float().cpu()
        mx, hf, td = per_chunk_metrics(z)
        print(f"[KV Ablation Pigeon] {lbl.replace(chr(10),' '):48s} | max|z|={mx.max():.2f} | HF {hf[:6].mean():.3f}->{hf[30:].mean():.3f} | TD {td[:6].mean():.3f}->{td[30:].mean():.3f}", flush=True)
        res.append((lbl, z))
        del m, head
        torch.cuda.empty_cache()

    vae, vae_scale = load_wan_vae(wan_dir, device=device, dtype=torch.bfloat16)
    fig, axes = plt.subplots(len(res), 4, figsize=(17, 10.5), dpi=130)
    for ri, (lbl, z) in enumerate(res):
        vid = decode_latents_to_uint8(z, vae, vae_scale)[0].numpy()
        for ci, ts in enumerate([0.5, 10.0, 20.0, 30.0]):
            axes[ri, ci].imshow(vid[min(len(vid)-1, int(round(ts * 16)))])
            if ri == 0: axes[ri, ci].set_title(f"t = {ts:.1f}s")
            if ci == 0: axes[ri, ci].set_ylabel(lbl, fontsize=9)
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
    plt.suptitle("Controlled Exp 3D: KV-Cache / Participative Compression Ablation on Case 7 Pigeon (Stage 2, seed=0)", fontsize=12.5, y=0.995)
    plt.tight_layout()
    plt.savefig(out_dir / "exp3d_pigeon_kv_ablation.png", bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved exp3d_pigeon_kv_ablation.png", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["teacher", "prompt_swap", "30s_waves", "30s_snow", "30s_kv_ablat"])
    args = parser.parse_args()
    device = torch.device("cuda:0")
    if args.task == "teacher":
        run_teacher_5s(device)
    elif args.task == "prompt_swap":
        run_prompt_swap(device)
    elif args.task == "30s_waves":
        run_30s_hybrid_single(3, "MovieGen #3 Big Sur Waves", "exp3c_30s_waves_hybrid.png", device)
    elif args.task == "30s_snow":
        run_30s_hybrid_single(1, "Case 6 Snow Mammoths", "exp3c_30s_snow_hybrid.png", device)
    elif args.task == "30s_kv_ablat":
        run_30s_kv_ablation(device)


if __name__ == "__main__":
    main()
