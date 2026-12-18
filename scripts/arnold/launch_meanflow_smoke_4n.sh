#!/usr/bin/env bash
# Single-command ARNOLD 4-node (32xH100) Smoke Test launcher for MeanFlow.
# Entrypoint command in ARNOLD:
#   bash /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/launch_meanflow_smoke_4n.sh
# Override run ID on retry:
#   ARFM_RUN_ID=mf_smoke_4n_002 bash /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/launch_meanflow_smoke_4n.sh
set -Eeuo pipefail

export ARFM_RUN_ID="${ARFM_RUN_ID:-mf_smoke_4n_002}"
export ARFM_NNODES="${ARFM_NNODES:-4}"
export ARFM_PHASES="${ARFM_PHASES:-stage1,stage2}"
export ARFM_WORKSPACE="${ARFM_WORKSPACE:-/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap}"
export ARFM_EXPERIMENT_ROOT="${ARFM_EXPERIMENT_ROOT:-$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow}"
export ARFM_REPO_URL="${ARFM_REPO_URL:-https://github.com/Tangent0308/ARFLowMap.git}"
export ARFM_REPO_BRANCH="${ARFM_REPO_BRANCH:-repro/ar-video-flowmap}"
export ARFM_REPO_COMMIT="${ARFM_REPO_COMMIT:-36593d2ac675bd959560c821dc9a75775724dedc}"
export ARFM_STAGE1_ARGS="${ARFM_STAGE1_ARGS:---updates 4 --global_batch_size 32 --save_every 4 --no_preview}"
export ARFM_STAGE2_ARGS="${ARFM_STAGE2_ARGS:---updates 4 --global_batch_size 32 --save_every 4 --no_preview --prompt_prefetch_steps 4}"

exec bash "$ARFM_WORKSPACE/scripts/arnold/bootstrap_arnold.sh"
