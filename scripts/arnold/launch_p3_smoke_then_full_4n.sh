#!/usr/bin/env bash
# Single-command ARNOLD 4-node (32xH100) Chained Launcher for P3 Progressive Distillation:
#   16-step pi-Flow (max_jump=16) -> Bridge (max_jump=32 -> 64) -> 4-step deterministic SF-DMD
set -Eeuo pipefail
exec 2>&1

export ARFM_NNODES="${ARFM_NNODES:-4}"
export ARFM_WORKSPACE="${ARFM_WORKSPACE:-/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap}"
export ARFM_EXPERIMENT_ROOT="${ARFM_EXPERIMENT_ROOT:-$ARFM_WORKSPACE/outputs/p3_progressive_piflow16_dmd}"
export ARFM_RUNNER_SCRIPT="scripts/arnold/run_p3_arnold.sh"
export ARFM_CONFIG="${ARFM_CONFIG:-configs/p3_progressive_piflow16_dmd.yaml}"
export ARFM_REPO_URL="${ARFM_REPO_URL:-https://github.com/Tangent0308/ARFLowMap.git}"
export ARFM_REPO_BRANCH="${ARFM_REPO_BRANCH:-repro/ar-video-flowmap}"
export ARFM_REPO_COMMIT="${ARFM_REPO_COMMIT:-dd64f53968bc7420264b1798b27544f574419b19}"

ARFM_SMOKE_RUN_ID="${ARFM_SMOKE_RUN_ID:-p3_smoke_4n_001}"
ARFM_FULL_RUN_ID="${ARFM_FULL_RUN_ID:-p3_full_4n_001}"
NODE="${ARNOLD_ID:?ARNOLD_ID must be set}"

SHARED_VENV="${ARFM_ENV:-/tmp/arflowmap-p3-${ARFM_SMOKE_RUN_ID}-node${NODE}-env}"
SMOKE_ROOT="$ARFM_EXPERIMENT_ROOT/runs/$ARFM_SMOKE_RUN_ID"

echo "[p3-chain][node${NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP 1/2: 4-Node Smoke ($ARFM_SMOKE_RUN_ID)"
(
  export ARFM_RUN_ID="$ARFM_SMOKE_RUN_ID"
  export ARFM_PHASES="p1_16step,bridge_j32,bridge_j64,dmd"
  export ARFM_ENV="$SHARED_VENV"
  export ARFM_P1_ARGS="--max_jump_intervals 16 --num_source_states 16 --source_sample_size 8 --updates 2 --global_batch_size 32 --save_every 2 --no_preview"
  export ARFM_J32_ARGS="--max_jump_intervals 32 --num_source_states 8 --source_sample_size 8 --lr 5e-6 --updates 1 --global_batch_size 32 --save_every 1 --no_preview"
  export ARFM_J64_ARGS="--max_jump_intervals 64 --num_source_states 8 --source_sample_size 8 --lr 5e-6 --updates 1 --global_batch_size 32 --save_every 1 --no_preview"
  export ARFM_DMD_ARGS="--updates 2 --global_batch_size 32 --dfake_ratio 5 --lambda_fm 0.05 --save_every 2 --no_preview --prompt_prefetch_steps 2"
  bash "$ARFM_WORKSPACE/scripts/arnold/bootstrap_arnold.sh"
)

echo "[p3-chain][node${NODE}] Waiting for all ${ARFM_NNODES} nodes to pass smoke & confirm SUCCESS.json ..."
waited=0
while true; do
  for f in "$SMOKE_ROOT"/nodes/*/failure.json; do
    if [[ -f "$f" ]]; then
      echo "[p3-chain][node${NODE}] ERROR: Smoke failed ($f); aborting full run!" >&2
      exit 1
    fi
  done
  all_done=1
  if [[ ! -f "$SMOKE_ROOT/SUCCESS.json" ]]; then
    all_done=0
  else
    for (( i=0; i<ARFM_NNODES; i++ )); do
      [[ "$(cat "$SMOKE_ROOT/nodes/$i/phase" 2>/dev/null || echo "")" == "done" ]] || { all_done=0; break; }
    done
  fi
  (( all_done == 1 )) && break
  (( waited >= 600 )) && { echo "[p3-chain][node${NODE}] ERROR: Timed out on smoke barrier" >&2; exit 1; }
  sleep 5
  waited=$((waited + 5))
done

rm -rf "/tmp/arflowmap-${ARFM_SMOKE_RUN_ID}-node${NODE}" || true
sleep 5

echo "[p3-chain][node${NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] SMOKE PASSED! STEP 2/2: 4-Node Full ($ARFM_FULL_RUN_ID)"
export ARFM_RUN_ID="$ARFM_FULL_RUN_ID"
export ARFM_PHASES="${ARFM_FULL_PHASES:-p1_16step,bridge_j32,bridge_j64,dmd,eval5s}"
export ARFM_ENV="$SHARED_VENV"
export ARFM_USE_EXISTING_VENV=1
export ARFM_P1_ARGS="${ARFM_FULL_P1_ARGS:---max_jump_intervals 16 --num_source_states 16 --source_sample_size 8 --updates 96 --global_batch_size 32 --save_every 32 --preview_nfe 16}"
export ARFM_J32_ARGS="${ARFM_FULL_J32_ARGS:---max_jump_intervals 32 --num_source_states 8 --source_sample_size 8 --lr 5e-6 --updates 24 --global_batch_size 32 --save_every 24 --no_preview}"
export ARFM_J64_ARGS="${ARFM_FULL_J64_ARGS:---max_jump_intervals 64 --num_source_states 8 --source_sample_size 8 --lr 5e-6 --updates 24 --global_batch_size 32 --save_every 24 --preview_nfe 4}"
export ARFM_DMD_ARGS="${ARFM_FULL_DMD_ARGS:---updates 600 --global_batch_size 32 --dfake_ratio 5 --lambda_fm 0.05 --save_every 100 --prompt_prefetch_steps 32}"
export ARFM_EVAL5S_ARGS="${ARFM_FULL_EVAL5S_ARGS:---seeds 0 1 2 3 4 --num_steps 4}"

exec bash "$ARFM_WORKSPACE/scripts/arnold/bootstrap_arnold.sh"
