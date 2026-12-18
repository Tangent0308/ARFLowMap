"""VBench (5s) and VBench-Long (30s, 16-clip ΔIQ/ΔAQ) evaluation wrapper.

Run using /opt/tiger/vbench_venv/bin/python:
  5s VBench:
    /opt/tiger/vbench_venv/bin/python ar_flowmap/eval/eval_vbench.py \
        --mode 5s --video_dir outputs/.../videos_5s --output_dir outputs/.../vbench_5s

  30s VBench-Long (16 clips of ~2s, computes DD, AQ, IQ, ΔIQ, ΔAQ):
    /opt/tiger/vbench_venv/bin/python ar_flowmap/eval/eval_vbench.py \
        --mode 30s --video_dir outputs/.../videos_30s --output_dir outputs/.../vbench_30s
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List

import av
import imageio
import numpy as np
import torch


# Official VBench normalization bounds & weights (from VBench repo)
NORMALIZED_DIM_BOUNDS = {
    "subject_consistency": (0.1462, 1.0),
    "background_consistency": (0.2615, 1.0),
    "temporal_flickering": (0.6293, 1.0),
    "motion_smoothness": (0.706, 0.9975),
    "dynamic_degree": (0.0, 1.0),
    "aesthetic_quality": (0.0, 1.0),
    "imaging_quality": (0.0, 1.0),
    "object_class": (0.0, 1.0),
    "multiple_objects": (0.0, 1.0),
    "human_action": (0.0, 1.0),
    "color": (0.0, 1.0),
    "spatial_relationship": (0.0, 1.0),
    "scene": (0.0, 0.8222),
    "appearance_style": (0.0009, 0.2855),
    "temporal_style": (0.0, 0.364),
    "overall_consistency": (0.0, 0.364),
}

QUALITY_DIMS = [
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "aesthetic_quality",
    "imaging_quality",
    "dynamic_degree",
]
QUALITY_WEIGHTS = {
    "subject_consistency": 1.0,
    "background_consistency": 1.0,
    "temporal_flickering": 1.0,
    "motion_smoothness": 1.0,
    "aesthetic_quality": 1.0,
    "imaging_quality": 1.0,
    "dynamic_degree": 0.5,
}
SEMANTIC_DIMS = [
    "object_class",
    "multiple_objects",
    "human_action",
    "color",
    "spatial_relationship",
    "scene",
    "appearance_style",
    "temporal_style",
    "overall_consistency",
]
LONG_DIMS = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
    "overall_consistency",
]


def normalize_dim(dim: str, raw_score: float) -> float:
    lo, hi = NORMALIZED_DIM_BOUNDS[dim]
    return float((raw_score - lo) / (hi - lo))


def aggregate_vbench_scores(raw_scores: Dict[str, float]) -> Dict[str, float]:
    """Compute official VBench Quality, Semantic, Total, and Dynamic percentages."""
    normed = {}
    for k, v in raw_scores.items():
        if k in NORMALIZED_DIM_BOUNDS:
            normed[k] = normalize_dim(k, v)

    q_num = sum(normed[d] * QUALITY_WEIGHTS[d] for d in QUALITY_DIMS if d in normed)
    q_den = sum(QUALITY_WEIGHTS[d] for d in QUALITY_DIMS if d in normed)
    quality = 100.0 * (q_num / q_den) if q_den > 0 else float("nan")

    s_vals = [normed[d] for d in SEMANTIC_DIMS if d in normed]
    semantic = 100.0 * float(np.mean(s_vals)) if s_vals else float("nan")

    total = (4.0 * quality + 1.0 * semantic) / 5.0 if (not np.isnan(quality) and not np.isnan(semantic)) else float("nan")
    dynamic = 100.0 * raw_scores["dynamic_degree"] if "dynamic_degree" in raw_scores else float("nan")
    return {
        "total": total,
        "quality": quality,
        "semantic": semantic,
        "dynamic": dynamic,
        "raw_scores": raw_scores,
        "normalized_pct": {k: 100.0 * v for k, v in normed.items()},
    }


def split_30s_videos_to_16_clips(video_dir: Path, clips_dir: Path, num_clips: int = 16) -> None:
    """Split each 30s MP4 into `num_clips` equal-length (~2s) clips named `{stem}_clip{c:02d}.mp4`."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(video_dir.glob("*.mp4"))
    for mp4 in mp4s:
        marker = clips_dir / f"{mp4.stem}_clip{num_clips - 1:02d}.mp4"
        if marker.exists():
            continue
        container = av.open(str(mp4))
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        container.close()
        total = len(frames)
        edges = np.linspace(0, total, num_clips + 1, dtype=int)
        for c in range(num_clips):
            clip_frames = frames[edges[c] : edges[c + 1]]
            if len(clip_frames) < 2:
                clip_frames = frames[max(0, edges[c] - 2) : edges[c + 1]]
            out_clip = clips_dir / f"{mp4.stem}_clip{c:02d}.mp4"
            imageio.mimsave(str(out_clip), clip_frames, fps=16)


def eval_5s(video_dir: Path, output_dir: Path, dims: List[str], mode: str = "vbench_standard") -> Dict:
    from vbench import VBench

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vbench_pkg_dir = Path(__import__("vbench").__file__).resolve().parent
    full_info = str(vbench_pkg_dir / "VBench_full_info.json")

    vb = VBench(device=device, full_info_dir=full_info, output_path=str(output_dir))
    vb.evaluate(
        videos_path=str(video_dir),
        name="eval_5s",
        dimension_list=dims,
        mode=mode,
    )
    res_file = output_dir / "eval_5s_eval_results.json"
    with open(res_file, "r") as f:
        data = json.load(f)

    raw_scores = {}
    for d in dims:
        if d in data:
            val = data[d][0] if isinstance(data[d], list) else data[d]
            if d == "imaging_quality" and val > 1.0:
                val = val / 100.0
            raw_scores[d] = float(val)

    summary = aggregate_vbench_scores(raw_scores)
    with open(output_dir / "summary_5s.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def eval_30s(video_dir: Path, output_dir: Path, num_clips: int = 16) -> Dict:
    from vbench import VBench

    output_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = output_dir / "clips_16"
    split_30s_videos_to_16_clips(video_dir, clips_dir, num_clips=num_clips)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vbench_pkg_dir = Path(__import__("vbench").__file__).resolve().parent
    full_info = str(vbench_pkg_dir / "VBench_full_info.json")
    vb = VBench(device=device, full_info_dir=full_info, output_path=str(output_dir))
    vb.evaluate(
        videos_path=str(clips_dir),
        name="eval_30s",
        dimension_list=LONG_DIMS,
        mode="custom_input",
    )

    res_file = output_dir / "eval_30s_eval_results.json"
    with open(res_file, "r") as f:
        data = json.load(f)

    # Parse per-clip scores to compute ΔIQ and ΔAQ (last 3 clips minus first 3 clips)
    summary = {"mean_scores": {}, "delta": {}}
    for d in LONG_DIMS:
        if d not in data:
            continue
        mean_val = float(data[d][0])
        if d != "imaging_quality" and mean_val <= 1.0:
            mean_val *= 100.0
        summary["mean_scores"][d] = mean_val

        if d in ("imaging_quality", "aesthetic_quality") and len(data[d]) > 1 and isinstance(data[d][1], list):
            first3, last3 = [], []
            for rec in data[d][1]:
                vpath = Path(rec["video_path"]).stem
                if "_clip" not in vpath:
                    continue
                c_idx = int(vpath.rsplit("_clip", 1)[1])
                sc = float(rec["video_results"])
                if d == "aesthetic_quality" and sc <= 1.0:
                    sc *= 100.0
                if c_idx < 3:
                    first3.append(sc)
                elif c_idx >= num_clips - 3:
                    last3.append(sc)
            if first3 and last3:
                summary["delta"][d] = float(np.mean(last3) - np.mean(first3))
                summary["delta"][f"{d}_first3"] = float(np.mean(first3))
                summary["delta"][f"{d}_last3"] = float(np.mean(last3))

    with open(output_dir / "summary_30s.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["5s", "30s"])
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dims", type=str, nargs="+", default=None)
    parser.add_argument("--vbench_mode", type=str, default="vbench_standard")
    args = parser.parse_args()

    if args.mode == "5s":
        dims = args.dims or (QUALITY_DIMS + SEMANTIC_DIMS)
        eval_5s(Path(args.video_dir), Path(args.output_dir), dims=dims, mode=args.vbench_mode)
    else:
        eval_30s(Path(args.video_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
