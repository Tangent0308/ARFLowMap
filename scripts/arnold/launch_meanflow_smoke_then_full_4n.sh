#!/usr/bin/env bash
# Single-command ARNOLD 4-node (32xH100) Chained Launcher: Smoke -> Full Reproduction (zero re-queuing!).
#
# Phase 1 (Smoke, ~10-15 min): runs mf_smoke_4n_001 (Stage 1 4 updates -> Stage 2 4 updates).
# Barrier: verifies SUCCESS.json, zero failure.json across all nodes, and all nodes at phase=done.
# Phase 2 (Full, ~24.4 h): reuses the already-built & CUDA-verified node-local venv and immediately
#          launches mf_full_4n_001 (Stage 1 2000 -> Stage 2 2000 -> 32-GPU 5s 946x5 sampling).
#
# Entrypoint command in ARNOLD (identical on all 4 workers):
#   bash /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/launch_meanflow_smoke_then_full_4n.sh
#
# Override run IDs on retry:
#   ARFM_SMOKE_RUN_ID=mf_smoke_4n_002 ARFM_FULL_RUN_ID=mf_full_4n_002 \
#     bash /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/launch_meanflow_smoke_then_full_4n.sh
set -Eeuo pipefail
exec 2>&1

export ARFM_NNODES="${ARFM_NNODES:-4}"
export ARFM_WORKSPACE="${ARFM_WORKSPACE:-/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap}"
export ARFM_EXPERIMENT_ROOT="${ARFM_EXPERIMENT_ROOT:-$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow}"
export ARFM_REPO_URL="${ARFM_REPO_URL:-https://github.com/Tangent0308/ARFLowMap.git}"
export ARFM_REPO_BRANCH="${ARFM_REPO_BRANCH:-repro/ar-video-flowmap}"
export ARFM_REPO_COMMIT="${ARFM_REPO_COMMIT:-36593d2ac675bd959560c821dc9a75775724dedc}"

ARFM_SMOKE_RUN_ID="${ARFM_SMOKE_RUN_ID:-mf_smoke_4n_002}"
ARFM_FULL_RUN_ID="${ARFM_FULL_RUN_ID:-mf_full_4n_001}"
NODE="${ARNOLD_ID:?ARNOLD_ID must be set}"

# Share one node-local venv across Smoke -> Full so Full skips rebuilding packages (~3-5 min saved per node)
SHARED_VENV="${ARFM_ENV:-/tmp/arflowmap-chain-${ARFM_SMOKE_RUN_ID}-node${NODE}-env}"
SMOKE_ROOT="$ARFM_EXPERIMENT_ROOT/runs/$ARFM_SMOKE_RUN_ID"

echo "========================================================================"
echo "[chain][node${NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP 1/2: 4-Node Smoke ($ARFM_SMOKE_RUN_ID)"
echo "========================================================================"

(
  export ARFM_RUN_ID="$ARFM_SMOKE_RUN_ID"
  export ARFM_PHASES="${ARFM_SMOKE_PHASES:-stage1,stage2}"
  export ARFM_ENV="$SHARED_VENV"
  export ARFM_STAGE1_ARGS="${ARFM_SMOKE_STAGE1_ARGS:---updates 4 --global_batch_size 32 --save_every 4 --no_preview}"
  export ARFM_STAGE2_ARGS="${ARFM_SMOKE_STAGE2_ARGS:---updates 4 --global_batch_size 32 --save_every 4 --no_preview --prompt_prefetch_steps 4}"
  bash "$ARFM_WORKSPACE/scripts/arnold/bootstrap_arnold.sh"
)

# ---- 4-Node Barrier: wait until SUCCESS.json exists AND all nodes reached phase=done with zero failures ----
echo "[chain][node${NODE}] Waiting for all ${ARFM_NNODES} nodes to finish smoke & confirm SUCCESS.json ..."
waited=0
max_wait=600
while true; do
  for f in "$SMOKE_ROOT"/nodes/*/failure.json; do
    if [[ -f "$f" ]]; then
      echo "[chain][node${NODE}] ERROR: Smoke test failed ($f); aborting full run!" >&2
      exit 1
    fi
  done

  all_done=1
  if [[ ! -f "$SMOKE_ROOT/SUCCESS.json" ]]; then
    all_done=0
  else
    for (( i=0; i<ARFM_NNODES; i++ )); do
      p="$(cat "$SMOKE_ROOT/nodes/$i/phase" 2>/dev/null || echo "")"
      if [[ "$p" != "done" ]]; then
        all_done=0
        break
      fi
    done
  fi

  if (( all_done == 1 )); then
    break
  fi
  if (( waited >= max_wait )); then
    echo "[chain][node${NODE}] ERROR: Timed out waiting for smoke barrier ($SMOKE_ROOT)" >&2
    exit 1
  fi
  sleep 5
  waited=$((waited + 5))
done

# Clean up smoke node-local repo checkout & let rendezvous port settle cleanly
rm -rf "/tmp/arflowmap-${ARFM_SMOKE_RUN_ID}-node${NODE}" || true
sleep 5

echo "========================================================================"
echo "[chain][node${NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] SMOKE PASSED! STEP 2/2: 4-Node Full ($ARFM_FULL_RUN_ID)"
echo "========================================================================"

export ARFM_RUN_ID="$ARFM_FULL_RUN_ID"
export ARFM_PHASES="${ARFM_FULL_PHASES:-stage1,stage2,eval5s}"
export ARFM_ENV="$SHARED_VENV"
export ARFM_USE_EXISTING_VENV=1
export ARFM_STAGE1_ARGS="${ARFM_FULL_STAGE1_ARGS:---updates 2000 --global_batch_size 32 --save_every 250}"
export ARFM_STAGE2_ARGS="${ARFM_FULL_STAGE2_ARGS:---updates 2000 --global_batch_size 32 --save_every 250 --prompt_prefetch_steps 32}"
export ARFM_EVAL5S_ARGS="${ARFM_FULL_EVAL5S_ARGS:---seeds 0 1 2 3 4 --num_steps 4}"

exec bash "$ARFM_WORKSPACE/scripts/arnold/bootstrap_arnold.sh"
