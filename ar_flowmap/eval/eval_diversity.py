"""Sample diversity evaluation in V-JEPA 2 and VideoMAE feature spaces (Paper Section 5.1 & Appendix C.6).

Following PDD [33]: for each prompt with 5 generated seeds (0..4), encode each video into a pooled
feature vector and compute the mean pairwise cosine distance (1 - cos) and L2 distance across the
C(5,2)=10 pairs, then average over all prompts.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import av
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def load_video_frames_uniform(mp4_path: Path, num_frames: int = 16) -> np.ndarray:
    """Uniformly sample `num_frames` RGB uint8 frames [T, H, W, 3] from an MP4 file."""
    container = av.open(str(mp4_path))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    total = len(frames)
    if total == 0:
        raise ValueError(f"Empty video: {mp4_path}")
    idxs = np.linspace(0, total - 1, num_frames, dtype=int)
    return np.stack([frames[i] for i in idxs], axis=0)


def group_videos_by_prompt(video_dir: Path, expected_seeds: int = 5) -> Dict[str, List[Path]]:
    """Group `{prompt}-{seed}.mp4` files by prompt prefix."""
    groups: Dict[str, List[Tuple[int, Path]]] = defaultdict(list)
    for p in sorted(video_dir.glob("*.mp4")):
        stem = p.stem
        if "-" not in stem:
            continue
        prefix, seed_str = stem.rsplit("-", 1)
        if not seed_str.isdigit():
            continue
        groups[prefix].append((int(seed_str), p))
    valid = {}
    for k, items in groups.items():
        if len(items) >= 2:
            items.sort(key=lambda x: x[0])
            valid[k] = [p for _, p in items[:expected_seeds]]
    return valid


def compute_pairwise_diversity(feats_by_prompt: Dict[str, List[torch.Tensor]]) -> Dict[str, float]:
    """Compute mean pairwise cosine distance (1 - cos) and L2 distance across seeds per prompt."""
    cos_dists = []
    l2_dists = []
    for _, vecs in feats_by_prompt.items():
        if len(vecs) < 2:
            continue
        mat = torch.stack(vecs, dim=0).float()
        s = mat.shape[0]
        mat_norm = F.normalize(mat, dim=-1)
        cos_sim = mat_norm @ mat_norm.t()
        l2_mat = torch.cdist(mat, mat, p=2)
        iu = torch.triu_indices(s, s, offset=1)
        cos_dists.append((1.0 - cos_sim[iu[0], iu[1]]).mean().item())
        l2_dists.append(l2_mat[iu[0], iu[1]].mean().item())
    return {
        "num_prompts": len(cos_dists),
        "cos_dist": float(np.mean(cos_dists)) if cos_dists else float("nan"),
        "l2_dist": float(np.mean(l2_dists)) if l2_dists else float("nan"),
    }


@torch.no_grad()
def evaluate_encoder(
    groups: Dict[str, List[Path]],
    encoder_name: str,
    model_id: str,
    num_frames: int,
    device: str = "cuda",
) -> Dict[str, float]:
    from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor

    print(f"[Diversity] Loading {encoder_name}: {model_id}...", flush=True)
    try:
        processor = AutoVideoProcessor.from_pretrained(model_id)
    except Exception:
        processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    feats_by_prompt: Dict[str, List[torch.Tensor]] = {}
    for prompt, paths in tqdm(groups.items(), desc=f"Encoding {encoder_name}"):
        vecs = []
        for mp4 in paths:
            frames = load_video_frames_uniform(mp4, num_frames=num_frames)
            inputs = processor(list(frames), return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if hasattr(model, "get_vision_features"):
                    out = model.get_vision_features(**inputs)
                else:
                    out = model(**inputs)
            if hasattr(out, "last_hidden_state"):
                feat = out.last_hidden_state.float().mean(dim=1).squeeze(0).cpu()
            elif isinstance(out, torch.Tensor):
                feat = out.float().mean(dim=1).squeeze(0).cpu() if out.ndim == 3 else out.float().squeeze(0).cpu()
            else:
                feat = out[0].float().mean(dim=1).squeeze(0).cpu()
            vecs.append(feat)
        feats_by_prompt[prompt] = vecs

    del model
    torch.cuda.empty_cache()
    return compute_pairwise_diversity(feats_by_prompt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--vjepa2_id", type=str, default="facebook/vjepa2-vitl-fpc64-256")
    parser.add_argument("--videomae_id", type=str, default="MCG-NJU/videomae-base")
    parser.add_argument("--skip_vjepa2", action="store_true")
    parser.add_argument("--skip_videomae", action="store_true")
    args = parser.parse_args()

    vdir = Path(args.video_dir)
    groups = group_videos_by_prompt(vdir)
    print(f"[Diversity] Found {len(groups)} prompt groups in {vdir}", flush=True)
    results = {"video_dir": str(vdir), "num_groups": len(groups)}

    if not args.skip_vjepa2:
        results["vjepa2"] = evaluate_encoder(groups, "V-JEPA 2", args.vjepa2_id, num_frames=16)
        print(f"  V-JEPA 2 : {results['vjepa2']}", flush=True)
    if not args.skip_videomae:
        results["videomae"] = evaluate_encoder(groups, "VideoMAE", args.videomae_id, num_frames=16)
        print(f"  VideoMAE : {results['videomae']}", flush=True)

    out_path = Path(args.output_json) if args.output_json else vdir / "diversity_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Diversity] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
