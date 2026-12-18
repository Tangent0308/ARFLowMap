"""Run all 16 official VBench dimensions in parallel across 8 GPUs and aggregate Total/Quality/Semantic/Dynamic.

Launch:
    /opt/tiger/vbench_venv/bin/python ar_flowmap/eval/eval_vbench_parallel.py \
        --video_dir outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos \
        --output_dir outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/vbench_16dim
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from eval_vbench import QUALITY_DIMS, SEMANTIC_DIMS, aggregate_vbench_scores

# Balanced 8-GPU bucket assignment (slowest dims: imaging_quality, motion_smoothness, object_class/multiple_objects get dedicated GPUs)
GPU_BUCKETS = [
    ["imaging_quality"],
    ["motion_smoothness", "temporal_flickering"],
    ["dynamic_degree", "aesthetic_quality"],
    ["subject_consistency", "background_consistency"],
    ["object_class", "multiple_objects"],
    ["human_action", "color"],
    ["spatial_relationship", "scene"],
    ["appearance_style", "temporal_style", "overall_consistency"],
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "eval_vbench.py"

    t0 = time.time()
    procs = []
    for bi, dims in enumerate(GPU_BUCKETS):
        gpu_id = args.gpus[bi % len(args.gpus)]
        b_out = out_dir / f"bucket_{bi}"
        b_out.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        log_f = open(b_out / "run.log", "w")
        cmd = [
            sys.executable,
            str(script),
            "--mode", "5s",
            "--vbench_mode", "vbench_standard",
            "--dims", *dims,
            "--video_dir", args.video_dir,
            "--output_dir", str(b_out),
        ]
        print(f"[GPU {gpu_id}] bucket {bi}: {dims}", flush=True)
        p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((bi, dims, b_out, p, log_f))

    failed = []
    for bi, dims, b_out, p, log_f in procs:
        rc = p.wait()
        log_f.close()
        if rc != 0:
            failed.append((bi, dims, rc))
            print(f"[FAILED] bucket {bi} ({dims}) exit={rc}; check {b_out / 'run.log'}", flush=True)
        else:
            print(f"[DONE] bucket {bi} ({dims}) elapsed={time.time()-t0:.0f}s", flush=True)

    # Merge all completed raw_scores
    merged_raw = {}
    for bi, dims, b_out, _, _ in procs:
        sfile = b_out / "summary_5s.json"
        if sfile.exists():
            d = json.load(open(sfile))
            merged_raw.update(d.get("raw_scores", {}))

    summary = aggregate_vbench_scores(merged_raw)
    summary["missing_dims"] = [d for d in (QUALITY_DIMS + SEMANTIC_DIMS) if d not in merged_raw]
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_dir / "summary_16dim.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("=== MERGED 16-DIM VBENCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
