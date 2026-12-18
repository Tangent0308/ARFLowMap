#!/usr/bin/env bash
# Post-checkout ARNOLD multi-node worker runner for ARVideoFlowMap MeanFlow distillation.
# Invoked by scripts/arnold/bootstrap_arnold.sh after cloning code to node-local /tmp.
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

ARFM_PHASES="${ARFM_PHASES:-stage1,stage2}"
ARFM_CONFIG="${ARFM_CONFIG:-configs/p2_causal_forcing_meanflow.yaml}"
ARFM_UNCERTAINTY_CKPT="${ARFM_UNCERTAINTY_CKPT:-$ARFM_WORKSPACE/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt}"
ARFM_STAGE1_CKPT="${ARFM_STAGE1_CKPT:-}"
ARFM_STAGE1_ARGS="${ARFM_STAGE1_ARGS:-}"
ARFM_STAGE2_ARGS="${ARFM_STAGE2_ARGS:-}"
ARFM_EVAL5S_ARGS="${ARFM_EVAL5S_ARGS:-}"
ARFM_WATCH_INTERVAL="${ARFM_WATCH_INTERVAL:-15}"
ARFM_KILL_GRACE="${ARFM_KILL_GRACE:-10}"
ARFM_ENV="${ARFM_ENV:-/tmp/arflowmap-${ARFM_RUN_ID}-node${ARFM_NODE}-env}"

set_phase() {
  local p="$1"
  echo "$p" > "$ARFM_PHASE_FILE"
  echo "[node${ARFM_NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] === PHASE: $p ==="
}

has_phase() {
  local target="$1"
  [[ ",${ARFM_PHASES}," == *",${target},"* ]]
}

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
      while kill -0 "$pid" 2>/dev/null && (( waited < ARFM_KILL_GRACE )); do
        sleep 1
        waited=$((waited + 1))
      done
      kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 99
    fi
    sleep "$ARFM_WATCH_INTERVAL"
  done
  wait "$pid"
}

wait_for_file() {
  local target="$1"
  local max_checks="${2:-120}"
  local interval="${3:-5}"
  local i=0
  while (( i < max_checks )); do
    if [[ -f "$target" ]]; then
      return 0
    fi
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

# 1. Stage assets (read-only symlink to NAS) & third_party (copy 28MB to node-local /tmp so imports avoid NAS)
set_phase "environment"
if [[ ! -e "$REPO_ROOT/assets" ]]; then
  ln -s "$ARFM_WORKSPACE/assets" "$REPO_ROOT/assets"
fi
if [[ ! -e "$REPO_ROOT/third_party" ]]; then
  echo "[node${ARFM_NODE}] Copying third_party/ to node-local $REPO_ROOT/third_party ..."
  cp -a "$ARFM_WORKSPACE/third_party" "$REPO_ROOT/third_party"
fi

export ARFM_ENV
export ARFM_CUDA_DIAG="$ARFM_RUN_ROOT/bootstrap/node${ARFM_NODE}-cuda.txt"
bash "$REPO_ROOT/scripts/arnold/setup_env.sh"

VENV_PY="$ARFM_ENV/bin/python"

# Runtime & NCCL exports matching cluster conventions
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

# 2. Parse ARNOLD_WORKER_HOSTS first entry (supports both [IPv6]:port and host:port)
FIRST_HOST="${ARNOLD_WORKER_HOSTS%%,*}"
if [[ "$FIRST_HOST" == \[*\]* ]]; then
  MASTER_ADDR="${FIRST_HOST%%]*}"
  MASTER_ADDR="${MASTER_ADDR#[}"
  MASTER_PORT="${FIRST_HOST##*:}"
else
  MASTER_ADDR="${FIRST_HOST%:*}"
  MASTER_PORT="${FIRST_HOST##*:}"
fi

echo "[node${ARFM_NODE}] Rendezvous: nnodes=${ARFM_NNODES} nproc=${ARNOLD_WORKER_GPU} node_rank=${ARFM_NODE} master=${MASTER_ADDR}:${MASTER_PORT}"

TORCHRUN_BASE=(
  "$VENV_PY" -m torch.distributed.run
  --nnodes="$ARFM_NNODES"
  --nproc_per_node="$ARNOLD_WORKER_GPU"
  --node_rank="$ARFM_NODE"
  --master_addr="$MASTER_ADDR"
  --master_port="$MASTER_PORT"
  --max_restarts=0
  --tee=3
)

STAGE1_DIR="$ARFM_RUN_ROOT/stage1"
STAGE2_DIR="$ARFM_RUN_ROOT/stage2"
EVAL5S_DIR="$ARFM_RUN_ROOT/eval_5s"
STAGE1_FINAL_CKPT="$ARFM_STAGE1_CKPT"
STAGE2_FINAL_CKPT=""

# 3. Phase: Stage 1 (Teacher-Forcing MeanFlow)
if has_phase "stage1"; then
  set_phase "stage1"
  mkdir -p "$STAGE1_DIR" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/stage1-ranks"
  # shellcheck disable=SC2206
  S1_EXTRA=( $ARFM_STAGE1_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" \
    --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/stage1-ranks" \
    -m ar_flowmap.trainers.stage1_meanflow \
    --config "$ARFM_CONFIG" \
    --uncertainty_ckpt "$ARFM_UNCERTAINTY_CKPT" \
    --output_dir "$STAGE1_DIR" \
    "${S1_EXTRA[@]}"

  wait_for_file "$STAGE1_DIR/TRAIN_DONE" 120 5
  STAGE1_FINAL_CKPT="$("$VENV_PY" -c "import json; print(json.load(open('$STAGE1_DIR/TRAIN_DONE'))['final_ckpt'])")"
  echo "[node${ARFM_NODE}] Stage 1 finished -> $STAGE1_FINAL_CKPT"
fi

# 4. Phase: Stage 2 (Self-Forcing MeanFlow + Online Anti-Drifting n=1)
if has_phase "stage2"; then
  set_phase "stage2"
  if [[ -z "$STAGE1_FINAL_CKPT" || ! -f "$STAGE1_FINAL_CKPT" ]]; then
    echo "[node${ARFM_NODE}] ERROR: Stage 1 checkpoint missing: $STAGE1_FINAL_CKPT" >&2
    exit 1
  fi
  mkdir -p "$STAGE2_DIR" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/stage2-ranks"
  # shellcheck disable=SC2206
  S2_EXTRA=( $ARFM_STAGE2_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" \
    --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/stage2-ranks" \
    -m ar_flowmap.trainers.stage2_meanflow \
    --config "$ARFM_CONFIG" \
    --stage1_ckpt "$STAGE1_FINAL_CKPT" \
    --uncertainty_ckpt "$ARFM_UNCERTAINTY_CKPT" \
    --output_dir "$STAGE2_DIR" \
    "${S2_EXTRA[@]}"

  wait_for_file "$STAGE2_DIR/TRAIN_DONE" 120 5
  STAGE2_FINAL_CKPT="$("$VENV_PY" -c "import json; print(json.load(open('$STAGE2_DIR/TRAIN_DONE'))['final_ckpt'])")"
  echo "[node${ARFM_NODE}] Stage 2 finished -> $STAGE2_FINAL_CKPT"
fi

# 5. Optional Phase: Distributed 5s 4-NFE Video Sampling (32 GPUs -> 4,730 VBench videos in ~25 min!)
if has_phase "eval5s"; then
  set_phase "eval5s"
  EVAL_CKPT="${STAGE2_FINAL_CKPT:-${ARFM_EVAL_CKPT:-$STAGE1_FINAL_CKPT}}"
  if [[ -z "$EVAL_CKPT" || ! -f "$EVAL_CKPT" ]]; then
    echo "[node${ARFM_NODE}] ERROR: eval5s enabled but checkpoint not found: $EVAL_CKPT" >&2
    exit 1
  fi
  mkdir -p "$EVAL5S_DIR/videos" "$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/eval5s-ranks"
  # shellcheck disable=SC2206
  E5_EXTRA=( $ARFM_EVAL5S_ARGS )
  run_watched "${TORCHRUN_BASE[@]}" \
    --log_dir="$ARFM_RUN_ROOT/logs/node${ARFM_NODE}/eval5s-ranks" \
    -m ar_flowmap.inference.sample_piflow \
    --config "$ARFM_CONFIG" \
    --mode meanflow \
    --ckpt "$EVAL_CKPT" \
    --prompt_file "$REPO_ROOT/third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt" \
    --vbench_names_file "$REPO_ROOT/third_party/Self-Forcing/prompts/vbench/all_dimension.txt" \
    --output_dir "$EVAL5S_DIR/videos" \
    "${E5_EXTRA[@]}"
fi

# 6. Node 0 writes SUCCESS.json
if [[ "$ARFM_NODE" == "0" ]]; then
  COMMIT_SHA="$(cat "$ARFM_RUN_ROOT/bootstrap/node0.commit.txt" 2>/dev/null || echo unknown)"
  "$VENV_PY" -c '
import json, os, sys
from datetime import datetime, timezone
out_path, run_id, commit, phases, s1, s2 = sys.argv[1:7]
payload = {
    "status": "success",
    "run_id": run_id,
    "commit": commit,
    "phases": phases,
    "stage1_ckpt": s1,
    "stage2_ckpt": s2,
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
os.replace(tmp, out_path)
print(f"[node0] Wrote {out_path}", flush=True)
' "$ARFM_RUN_ROOT/SUCCESS.json" "$ARFM_RUN_ID" "$COMMIT_SHA" "$ARFM_PHASES" "$STAGE1_FINAL_CKPT" "$STAGE2_FINAL_CKPT"
fi

set_phase "done"
