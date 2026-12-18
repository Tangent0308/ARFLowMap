#!/usr/bin/env bash
# Fast-Track P0 Reproduction Pipeline: Causal Forcing 1.3B AR Teacher + pi-Flow (K=128)
# Paper: "Analyzing and Improving FlowMap Distillation of Autoregressive Video Models" (arXiv:2611.31164v1)
set -euo pipefail

PROJ=/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap
PY=/opt/tiger/arflowmap_venv/bin/python
VBPY=/opt/tiger/vbench_venv/bin/python
CFG="$PROJ/configs/p0_causal_forcing_piflow.yaml"
OUT="$PROJ/outputs/p0_causal_forcing_piflow"

export PYTHONPATH="$PROJ"
export NCCL_DEBUG=WARN

echo "=== [1/5] Stage 0: Uncertainty Head + 64-bin Calibration + Fig. 4/5 Diagnostics ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.train_uncertainty \
  --config "$CFG" --steps 300 --calib_videos 64

echo "=== [2/5] Stage 1: Teacher-Forcing pi-Flow (64 updates, bs=32, Motion-Aware w=5) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage1_piflow \
  --config "$CFG" \
  --uncertainty_ckpt "$OUT/stage0_uncertainty_b10/uncertainty_head.pt"

echo "=== [3/5] Stage 2: Self-Forcing pi-Flow (64 updates, bs=32, Motion-Aware w=5 + Anti-Drifting n=5, gamma=5) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage2_piflow \
  --config "$CFG" \
  --stage1_ckpt "$OUT/stage1_tf_motion_aware/stage1_final.pt" \
  --uncertainty_ckpt "$OUT/stage0_uncertainty_b10/uncertainty_head.pt"

echo "=== [4/5] 8-GPU 4-NFE 5s Video Sampling (VBench 946 prompts x 5 seeds) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.inference.sample_piflow \
  --config "$CFG" --mode piflow \
  --ckpt "$OUT/stage2_sf_motion_aware_g5_n5/stage2_final.pt" \
  --prompt_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt" \
  --vbench_names_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension.txt" \
  --output_dir "$OUT/eval_5s_ours_piflow/videos"

echo "=== [5/5] 5s VBench + V-JEPA 2 / VideoMAE Diversity Evaluation ==="
"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench.py" \
  --mode 5s \
  --video_dir "$OUT/eval_5s_ours_piflow/videos" \
  --output_dir "$OUT/eval_5s_ours_piflow/vbench"

"$PY" "$PROJ/ar_flowmap/eval/eval_diversity.py" \
  --video_dir "$OUT/eval_5s_ours_piflow/videos" \
  --output_json "$OUT/eval_5s_ours_piflow/diversity.json"
