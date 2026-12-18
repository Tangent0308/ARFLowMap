#!/usr/bin/env bash
# P2 Reproduction Pipeline: Causal Forcing 1.3B AR Teacher + Finite-Difference MeanFlow
# Paper: "Analyzing and Improving FlowMap Distillation of Autoregressive Video Models" (arXiv:2611.31164v1)
# Note: Reuses Stage 0 Uncertainty Head from outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt
set -euo pipefail

PROJ=/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap
PY=/opt/tiger/arflowmap_venv/bin/python
VBPY=/opt/tiger/vbench_venv/bin/python
CFG="$PROJ/configs/p2_causal_forcing_meanflow.yaml"
OUT="$PROJ/outputs/p2_causal_forcing_meanflow"
UNC="$PROJ/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"

export PYTHONPATH="$PROJ"
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [1/5] Stage 1: Teacher-Forcing MeanFlow (2000 updates, bs=32, Motion-Aware w=5) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage1_meanflow \
  --config "$CFG" \
  --uncertainty_ckpt "$UNC"

echo "=== [2/5] Stage 2: Self-Forcing MeanFlow + Anti-Drifting (2000 updates, bs=32, w=5, gamma=5, n=1) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage2_meanflow \
  --config "$CFG" \
  --stage1_ckpt "$OUT/stage1_tf_meanflow_motion_aware/stage1_final.pt" \
  --uncertainty_ckpt "$UNC"

echo "=== [3/5] 8-GPU 4-NFE 5s Video Sampling (VBench 946 prompts x 5 seeds) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.inference.sample_piflow \
  --config "$CFG" --mode meanflow \
  --ckpt "$OUT/stage2_sf_meanflow_motion_aware_g5_n1/stage2_final.pt" \
  --prompt_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt" \
  --vbench_names_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension.txt" \
  --seeds 0 1 2 3 4 \
  --output_dir "$OUT/eval_full_vbench_ours_stage2/videos"

echo "=== [4/5] 5s 16-Dim Parallel VBench + V-JEPA 2 / VideoMAE Diversity ==="
"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench_parallel.py" \
  --video_dir "$OUT/eval_full_vbench_ours_stage2/videos" \
  --output_dir "$OUT/eval_full_vbench_ours_stage2/vbench_16dim"

"$PY" "$PROJ/ar_flowmap/eval/eval_diversity.py" \
  --video_dir "$OUT/eval_full_vbench_ours_stage2/videos" \
  --output_json "$OUT/eval_full_vbench_ours_stage2/diversity_full946.json"

echo "=== [5/5] 30s Deep Forcing Long-Video Sampling + VBench-Long (Delta IQ / Delta AQ) ==="
"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m ar_flowmap.inference.sample_30s_deepforcing \
  --config "$CFG" --mode meanflow \
  --ckpt "$OUT/stage2_sf_meanflow_motion_aware_g5_n1/stage2_final.pt" \
  --num_prompts 16 --seeds 0 1 \
  --output_dir "$OUT/eval_30s_16p/ours_stage2_meanflow"

"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench.py" \
  --mode 30s \
  --video_dir "$OUT/eval_30s_16p/ours_stage2_meanflow" \
  --output_dir "$OUT/eval_30s_16p/vbench_ours_stage2_meanflow"
