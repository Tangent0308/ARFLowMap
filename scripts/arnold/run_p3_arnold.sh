#!/usr/bin/env bash
# Post-checkout ARNOLD 4-node runner for P3 Progressive Distillation:
#   p1_16step (16-step pi-Flow, max_jump=16) -> bridge_j32 (max_jump=32) -> bridge_j64 (max_jump=64)
#   -> dmd (4-step deterministic PiFlowStudent SF-DMD + optional pi-Flow anchor) -> eval5s (32-GPU 5s sampling)
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

: "${ARFM_RUN_ROOT:?ARFM_RUN_ROOT required}"
: "${ARFM_RUN_ID:?ARFM_RUN_ID required}"
: "${ARFM_WORKSPACE:?ARFM_WORKSPACE required}"
: "${ARFM_NODE:?ARFM_NODE required}"
: "${ARFM_NNODES:?ARFM_NNODES required}"
: "${ARFM_PHASE_FILE:?ARFM_PHASE_FILE required}"
: "${ARNOLD_WORKER_HOSTS:?ARNOLD_WORKER_HOSTS required}"
: "${ARNOLD_WORKER_GPU:?ARNOLD_WORKER_GPU required}"

ARFM_PHASES="${ARFM_PHASES:-p1_16step,bridge_j32,bridge_j64,dmd,eval5s}"
ARFM_CONFIG="${ARFM_CONFIG:-configs/p3_progressive_piflow16_dmd.yaml}"
ARFM_UNCERTAINTY_CKPT="${ARFM_UNCERTAINTY_CKPT:-$ARFM_WORKSPACE/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt}"
ARFM_P1_ARGS="${ARFM_P1_ARGS:---max_jump_intervals 16 --num_source_states 16 --source_sample_size 8 --updates 96 --global_batch_size 32 --save_every 32 --preview_nfe 16}"
ARFM_J32_ARGS="${ARFM_J32_ARGS:---max_jump_intervals 32 --num_source_states 8 --source_sample_size 8 --lr 5e-6 --updates 24 --global_batch_size 32 --save_every 24 --no_preview}"
ARFM_J64_ARGS="${ARFM_J64_ARGS:---max_jump_intervals 64 --num_source_states 8 --source_sample_size 8 --lr 5e-6 --updates 24 --global_batch_size 32 --save_every 24 --preview_nfe 4}"
ARFM_DMD_ARGS="${ARFM_DMD_ARGS:---updates 600 --global_batch_size 32 --dfake_ratio 5 --lambda_fm 0.05 --save_every 100 --prompt_prefetch_steps 32}"
ARFM_EVAL5S_ARGS="${ARFM_EVAL5S_ARGS:---seeds 0 1 2 3 4 --num_steps 4}"
ARFM_INIT_CKPT="${ARFM_INIT_CKPT:-}"
ARFM_WATCH_INTERVAL="${ARFM_WATCH_INTERVAL:-15}"
ARFM_KILL_GRACE="${ARFM_KILL_GRACE:-10}"
ARFM_ENV="${ARFM_ENV:-/tmp/arflowmap-${ARFM_RUN_ID}-node${ARFM_NODE}-env}"

set_phase() {
  echo "$1" > "$ARFM_PHASE_FILE"
  echo "[node${ARFM_NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] === PHASE: $1 ==="
}

has_phase() { [[ ",${ARFM_PHASES}," == *",${1},"* ]]; }

peer_failed() {
  local f
  for f in "$ARFM_RUN_ROOT"/nodes/*/failure.json; do
    [[ -f "$f" ]] || continue
    if [[ "$f" != "$ARFM_RUN_ROOT/nodes/${ARFM_NODE}/failure.json" ]]; then
      echo "$f"
      return 0
    fi
  done
  return 1
}

run_watched() {
  "$@" &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    local fail_file
    if fail_file="$(peer_failed)"; then
      echo "[node${ARFM_NODE}] Another worker failed ($fail_file); terminating local pid=$pid ..." >&2
      kill -TERM "$pid" 2>/dev/null || true
      local waited=0
      while kill -0 "$pid" 2>/dev/null && (( waited < ARFM_KILL_GRACE )); do sleep 1; waited=$((waited + 1)); done
      kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 99
    fi
    sleep "$ARFM_WATCH_INTERVAL"
  done
  wait "$pid"
}

wait_for_file() {
  local target="$1" max_checks="${2:-120}" interval="${3:-5}" i=0
  while (( i < max_checks )); do
    [[ -f "$target" ]] && return 0
    local fail_file
    if fail_file="$(peer_failed)"; then
      echo "[node${ARFM_NODE}] Peer failure ($fail_file) while waiting for $target" >&2
      return 99
    fi
    sleep "$interval"
    i=$((i + 1))
  done
  echo "[node${ARFM_NODE}] ERROR: Timed out waiting for $target" >&2
  return 1
}

# 1. Stage assets & node-local third_party + setup venv
set_phase "environment"
[[ ! -e "$REPO_ROOT/assets" ]] && ln -s "$ARFM_WORKSPACE/assets" "$REPO_ROOT/assets"
if [[ ! -e "$REPO_ROOT/third_party" ]]; then
  cp -a "$ARFM_WORKSPACE/third_party" "$REPO_ROOT/third_party"
fi

export ARFM_ENV
export ARFM_CUDA_DIAG="$ARFM_RUN_ROOT/bootstrap/node${ARFM_NODE}-cuda.txt"
bash "$REPO_ROOT/scripts/arnold/setup_env.sh"

VENV_PY="$ARFM_ENV/bin/python"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/third_party/Causal-Forcing${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/arflowmap-inductor-$(id -u)"
cd "$REPO_ROOT"

FIRST_HOST="${ARNOLD_WORKER_HOSTS%%,*}"
if [[ "$FIRST_HOST" == \[*\]* ]]; then
  MASTER_ADDR="${FIRST_HOST%%]*}"; MASTER_ADDR="${MASTER_ADDR#[}"; MASTER_PORT="${FIRST_HOST##*:}"
else
  MASTER_ADDR="${FIRST_HOST%:*}"; MASTER_PORT="${FIRST_HOST##*:}"
fi
echo "[node${ARFM_NODE}] P3 Rendezvous: nnodes=${ARFM_NNODES} nproc=${ARNOLD_WORKER_GPU} node_rank=${ARFM_NODE} master=${MASTER_ADDR}:${MASTER_PORT}"

TORCHRUN_BASE=(
  "$VENV_PY" -m torch.distributed.run
  --nnodes="$ARFM_NNODES" --nproc_per_node="$ARNOLD_WORKER_GPU" --node_rank="$ARFM_NODE"
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" --max_restarts=0 --tee=3
)

CUR_CKPT="$ARFM_INIT_CKPT"
P1_CKPT=""
J64_CKPT=""
DMD_CKPT=""

# Phase 1: 16-step short-jump pi-Flow (max_jump=16)
if has_phase "p1_16step"; then
  set_phase "p1_16step"
  DIR="$ARFM_RUN_ROOT/p1_16step"
  mkdir -p "$DIR" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/p1-ranks"
  # shellcheck disable=SC2206
  EXTRA=( $ARFM_P1_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/p1-ranks" \
    -m ar_flowmap.trainers.stage1_piflow --config "$ARFM_CONFIG" \
    --uncertainty_ckpt "$ARFM_UNCERTAINTY_CKPT" --output_dir "$DIR" "${EXTRA[@]}"
  wait_for_file "$DIR/TRAIN_DONE" 120 5
  P1_CKPT="$("$VENV_PY" -c "import json; print(json.load(open('$DIR/TRAIN_DONE'))['final_ckpt'])")"
  CUR_CKPT="$P1_CKPT"
fi

# Phase 1.5a: Bridge max_jump=32
if has_phase "bridge_j32"; then
  set_phase "bridge_j32"
  DIR="$ARFM_RUN_ROOT/bridge_j32"
  mkdir -p "$DIR" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/j32-ranks"
  # shellcheck disable=SC2206
  EXTRA=( $ARFM_J32_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/j32-ranks" \
    -m ar_flowmap.trainers.stage1_piflow --config "$ARFM_CONFIG" \
    --init_from "$CUR_CKPT" --uncertainty_ckpt "$ARFM_UNCERTAINTY_CKPT" --output_dir "$DIR" "${EXTRA[@]}"
  wait_for_file "$DIR/TRAIN_DONE" 120 5
  CUR_CKPT="$("$VENV_PY" -c "import json; print(json.load(open('$DIR/TRAIN_DONE'))['final_ckpt'])")"
fi

# Phase 1.5b: Bridge max_jump=64
if has_phase "bridge_j64"; then
  set_phase "bridge_j64"
  DIR="$ARFM_RUN_ROOT/bridge_j64"
  mkdir -p "$DIR" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/j64-ranks"
  # shellcheck disable=SC2206
  EXTRA=( $ARFM_J64_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/j64-ranks" \
    -m ar_flowmap.trainers.stage1_piflow --config "$ARFM_CONFIG" \
    --init_from "$CUR_CKPT" --uncertainty_ckpt "$ARFM_UNCERTAINTY_CKPT" --output_dir "$DIR" "${EXTRA[@]}"
  wait_for_file "$DIR/TRAIN_DONE" 120 5
  J64_CKPT="$("$VENV_PY" -c "import json; print(json.load(open('$DIR/TRAIN_DONE'))['final_ckpt'])")"
  CUR_CKPT="$J64_CKPT"
fi

# Phase 2: 4-step deterministic SF-DMD + lightweight pi-Flow anchor
if has_phase "dmd"; then
  set_phase "dmd"
  DIR="$ARFM_RUN_ROOT/dmd"
  mkdir -p "$DIR" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/dmd-ranks"
  # shellcheck disable=SC2206
  EXTRA=( $ARFM_DMD_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/dmd-ranks" \
    -m ar_flowmap.trainers.stage2_piflow_dmd --config "$ARFM_CONFIG" \
    --init_ckpt "$CUR_CKPT" --uncertainty_ckpt "$ARFM_UNCERTAINTY_CKPT" --output_dir "$DIR" "${EXTRA[@]}"
  wait_for_file "$DIR/TRAIN_DONE" 120 5
  DMD_CKPT="$("$VENV_PY" -c "import json; print(json.load(open('$DIR/TRAIN_DONE'))['final_ckpt'])")"
  CUR_CKPT="$DMD_CKPT"
fi

# Optional 32-GPU 5s 4-NFE VBench video sampling
if has_phase "eval5s"; then
  set_phase "eval5s"
  DIR="$ARFM_RUN_ROOT/eval_5s"
  mkdir -p "$DIR/videos" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/eval5s-ranks"
  # shellcheck disable=SC2206
  EXTRA=( $ARFM_EVAL5S_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/eval5s-ranks" \
    -m ar_flowmap.inference.sample_piflow --config "$ARFM_CONFIG" --mode piflow \
    --ckpt "$CUR_CKPT" \
    --prompt_file "$REPO_ROOT/third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt" \
    --vbench_names_file "$REPO_ROOT/third_party/Self-Forcing/prompts/vbench/all_dimension.txt" \
    --output_dir "$DIR/videos" "${EXTRA[@]}"
fi

if [[ "$ARFM_NODE" == "0" ]]; then
  COMMIT_SHA="$(cat "$ARFM_RUN_ROOT/bootstrap/node0.commit.txt" 2>/dev/null || echo unknown)"
  "$VENV_PY" -c '
import json, os, sys
from datetime import datetime, timezone
out_path, run_id, commit, phases, p1, j64, dmd = sys.argv[1:8]
payload = {
    "status": "success", "run_id": run_id, "commit": commit, "phases": phases,
    "p1_16step_ckpt": p1, "bridge_j64_ckpt": j64, "dmd_ckpt": dmd,
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f: json.dump(payload, f, indent=2); f.write("\n")
os.replace(tmp, out_path)
' "$ARFM_RUN_ROOT/SUCCESS.json" "$ARFM_RUN_ID" "$COMMIT_SHA" "$ARFM_PHASES" "$P1_CKPT" "$J64_CKPT" "$DMD_CKPT"
fi

set_phase "done"
