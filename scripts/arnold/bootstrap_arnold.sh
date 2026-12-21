#!/usr/bin/env bash
# ARNOLD 4-node (32xH100) bootstrap script for ARVideoFlowMap MeanFlow distillation.
# Usage: Paste a preset block from scripts/arnold/settings/*.sh followed by this script
#        into the ARNOLD worker startup command (identical on all 4 nodes).
#
# All experiment outputs stay under the project's canonical workspace path:
#   /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/outputs/p2_causal_forcing_meanflow/runs/<ARFM_RUN_ID>/
set -Eeuo pipefail
exec 2>&1

# ---- Configurable defaults (override BEFORE invoking or in the settings block) ----
export ARFM_RUN_ID="${ARFM_RUN_ID:-}"
export ARFM_WORKSPACE="${ARFM_WORKSPACE:-/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap}"
export ARFM_EXPERIMENT_ROOT="${ARFM_EXPERIMENT_ROOT:-$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow}"
export ARFM_NNODES="${ARFM_NNODES:-4}"
export ARFM_PHASES="${ARFM_PHASES:-stage1,stage2}"
export ARFM_CONFIG="${ARFM_CONFIG:-configs/p2_causal_forcing_meanflow.yaml}"
export ARFM_UNCERTAINTY_CKPT="${ARFM_UNCERTAINTY_CKPT:-$ARFM_WORKSPACE/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt}"
export ARFM_STAGE1_CKPT="${ARFM_STAGE1_CKPT:-}"
export ARFM_STAGE1_ARGS="${ARFM_STAGE1_ARGS:-}"
export ARFM_STAGE2_ARGS="${ARFM_STAGE2_ARGS:-}"
export ARFM_EVAL5S_ARGS="${ARFM_EVAL5S_ARGS:-}"

export ARFM_REPO_URL="${ARFM_REPO_URL:-https://github.com/Tangent0308/ARFLowMap.git}"
export ARFM_REPO_BRANCH="${ARFM_REPO_BRANCH:-repro/ar-video-flowmap}"
export ARFM_REPO_COMMIT="${ARFM_REPO_COMMIT:-}"        # Pin exact 40-char SHA for reproducibility!
export ARFM_LOCAL_REPO_COPY="${ARFM_LOCAL_REPO_COPY:-0}" # Set 1 only for local dev smoke testing before git push
export GIT_TERMINAL_PROMPT=0

# Clear conflicting generic distributed variables so ARNOLD_WORKER_HOSTS governs rendezvous
unset PORT MASTER_ADDR MASTER_PORT NODE_RANK NNODES GPUS_PER_NODE || true

# ---- 1. Pre-flight checks (before cloning or touching NAS run dir) ----
if [[ -z "$ARFM_RUN_ID" || ! "$ARFM_RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "[bootstrap] ERROR: ARFM_RUN_ID must be non-empty and match ^[a-zA-Z0-9_-]+$ (got '$ARFM_RUN_ID')" >&2
  exit 1
fi
for v in ARNOLD_WORKER_HOSTS ARNOLD_WORKER_NUM ARNOLD_WORKER_GPU ARNOLD_ID; do
  if [[ -z "${!v:-}" ]]; then
    echo "[bootstrap] ERROR: Required ARNOLD env var $v is unset" >&2
    exit 1
  fi
done
if [[ "$ARNOLD_WORKER_NUM" != "$ARFM_NNODES" ]]; then
  echo "[bootstrap] ERROR: ARNOLD_WORKER_NUM ($ARNOLD_WORKER_NUM) != ARFM_NNODES ($ARFM_NNODES)" >&2
  exit 1
fi
if ! [[ "$ARNOLD_ID" =~ ^[0-9]+$ ]] || (( ARNOLD_ID < 0 || ARNOLD_ID >= ARFM_NNODES )); then
  echo "[bootstrap] ERROR: Invalid ARNOLD_ID=$ARNOLD_ID for ARFM_NNODES=$ARFM_NNODES" >&2
  exit 1
fi
if ! [[ "$ARNOLD_WORKER_GPU" =~ ^[0-9]+$ ]] || (( ARNOLD_WORKER_GPU <= 0 )); then
  echo "[bootstrap] ERROR: Invalid ARNOLD_WORKER_GPU=$ARNOLD_WORKER_GPU" >&2
  exit 1
fi

# Verify shared NAS assets exist before claiming run
for req in \
  "$ARFM_WORKSPACE/assets/wan_models/Wan2.1-T2V-1.3B/config.json" \
  "$ARFM_WORKSPACE/assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt" \
  "$ARFM_WORKSPACE/third_party/Causal-Forcing/wan/modules/causal_model.py" \
  "$ARFM_UNCERTAINTY_CKPT"; do
  if [[ ! -e "$req" ]]; then
    echo "[bootstrap] ERROR: Required shared NAS asset missing: $req" >&2
    exit 1
  fi
done
if [[ ",${ARFM_PHASES}," == *",stage1,"* || ",${ARFM_PHASES}," == *",p1_16step,"* || ",${ARFM_PHASES}," == *",bridge_j32,"* || ",${ARFM_PHASES}," == *",bridge_j64,"* ]]; then
  if ! compgen -G "$ARFM_WORKSPACE/assets/datasets/wan_14b_shards/*/shard-*.tar" >/dev/null; then
    echo "[bootstrap] ERROR: No Stage 1 tar shards found under $ARFM_WORKSPACE/assets/datasets/wan_14b_shards" >&2
    exit 1
  fi
fi
if [[ ",${ARFM_PHASES}," == *",stage2,"* || ",${ARFM_PHASES}," == *",dmd,"* ]]; then
  if [[ ! -f "$ARFM_WORKSPACE/assets/prompts/vidprom_filtered_extended.txt" ]]; then
    echo "[bootstrap] ERROR: Missing VidProM prompts file for Stage 2 / DMD" >&2
    exit 1
  fi
  if [[ ",${ARFM_PHASES}," == *",stage2,"* && ",${ARFM_PHASES}," != *",stage1,"* && ( -z "$ARFM_STAGE1_CKPT" || ! -f "$ARFM_STAGE1_CKPT" ) ]]; then
    echo "[bootstrap] ERROR: Running stage2 without stage1 requires valid ARFM_STAGE1_CKPT (got '$ARFM_STAGE1_CKPT')" >&2
    exit 1
  fi
fi

# ---- 2. NAS quota write probe & atomic node claim ----
NODE="$ARNOLD_ID"
RUNS_DIR="$ARFM_EXPERIMENT_ROOT/runs"
RUN_ROOT="$RUNS_DIR/$ARFM_RUN_ID"
BOOTSTRAP_DIR="$RUN_ROOT/bootstrap"
NODE_DIR="$RUN_ROOT/nodes/$NODE"

mkdir -p "$RUNS_DIR"
PROBE="$RUNS_DIR/.write_probe_${ARFM_RUN_ID}_node${NODE}_$$"
if ! (echo "ok" > "$PROBE" && rm -f "$PROBE") 2>/dev/null; then
  echo "[bootstrap] ERROR: Cannot write under $RUNS_DIR (check NAS quota!)" >&2
  exit 3
fi

if [[ -f "$RUN_ROOT/SUCCESS.json" || -d "$NODE_DIR" ]]; then
  echo "[bootstrap] ERROR: Run already used ($RUN_ROOT); pick a fresh ARFM_RUN_ID" >&2
  exit 2
fi

mkdir -p "$BOOTSTRAP_DIR"
if ! mkdir "$BOOTSTRAP_DIR/node${NODE}.claimed" 2>/dev/null; then
  echo "[bootstrap] ERROR: node${NODE} already started this run (scheduler retry rejected)" >&2
  exit 2
fi
mkdir -p "$NODE_DIR"

export ARFM_RUN_ROOT="$RUN_ROOT"
export ARFM_NODE="$NODE"
export ARFM_PHASE_FILE="$NODE_DIR/phase"
echo "checkout" > "$ARFM_PHASE_FILE"

# Mirror all subsequent stdout+stderr to bootstrap/node<i>.log
exec > >(tee -a "$BOOTSTRAP_DIR/node${NODE}.log") 2>&1

write_failure() {
  local rc=$1
  local line=$2
  local phase
  phase="$(cat "$ARFM_PHASE_FILE" 2>/dev/null || echo unknown)"
  local tmp="$NODE_DIR/failure.json.tmp"
  cat > "$tmp" <<EOF
{
  "node": $NODE,
  "run_id": "$ARFM_RUN_ID",
  "phase": "$phase",
  "exit_code": $rc,
  "line": $line,
  "timestamp_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  mv -f "$tmp" "$NODE_DIR/failure.json"
  echo "[bootstrap][node${NODE}] FAILED at phase=$phase line=$line rc=$rc" >&2
}

trap 'rc=$?; write_failure "$rc" "$LINENO"; exit "$rc"' ERR
trap 'write_failure 143 "$LINENO"; exit 143' TERM
trap 'write_failure 130 "$LINENO"; exit 130' INT

echo "[bootstrap][node${NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting run=$ARFM_RUN_ID phases=$ARFM_PHASES nnodes=$ARFM_NNODES gpus=$ARNOLD_WORKER_GPU"

# ---- 3. Checkout code strictly into node-local /tmp (never execute code from NAS) ----
LOCAL_REPO="/tmp/arflowmap-${ARFM_RUN_ID}-node${NODE}"
if [[ -e "$LOCAL_REPO" ]]; then
  echo "[bootstrap][node${NODE}] ERROR: Local checkout dir already exists: $LOCAL_REPO" >&2
  exit 1
fi

if [[ "$ARFM_LOCAL_REPO_COPY" == "1" ]]; then
  echo "[bootstrap][node${NODE}] Copying local dev repo into $LOCAL_REPO (ARFM_LOCAL_REPO_COPY=1) ..."
  mkdir -p "$LOCAL_REPO"
  cp -a "$ARFM_WORKSPACE/ar_flowmap" "$ARFM_WORKSPACE/configs" "$ARFM_WORKSPACE/scripts" "$ARFM_WORKSPACE/requirements-arnold.txt" "$LOCAL_REPO/"
  git -C "$ARFM_WORKSPACE" rev-parse HEAD > "$BOOTSTRAP_DIR/node${NODE}.commit.txt" 2>/dev/null || echo "local-dev" > "$BOOTSTRAP_DIR/node${NODE}.commit.txt"
else
  echo "[bootstrap][node${NODE}] Cloning $ARFM_REPO_URL (branch=$ARFM_REPO_BRANCH) into $LOCAL_REPO ..."
  git clone --branch "$ARFM_REPO_BRANCH" --single-branch "$ARFM_REPO_URL" "$LOCAL_REPO"
  if [[ -n "$ARFM_REPO_COMMIT" ]]; then
    git -C "$LOCAL_REPO" checkout --detach "$ARFM_REPO_COMMIT"
  fi
  git -C "$LOCAL_REPO" rev-parse HEAD > "$BOOTSTRAP_DIR/node${NODE}.commit.txt"
fi
echo "[bootstrap][node${NODE}] Resolved commit: $(cat "$BOOTSTRAP_DIR/node${NODE}.commit.txt")"

# ---- 4. Hand off to post-checkout worker script ----
ARFM_RUNNER_SCRIPT="${ARFM_RUNNER_SCRIPT:-scripts/arnold/run_arnold.sh}"
bash "$LOCAL_REPO/$ARFM_RUNNER_SCRIPT"
echo "[bootstrap][node${NODE}][$(date -u +%Y-%m-%dT%H:%M:%SZ)] === COMPLETED RUN $ARFM_RUN_ID ==="
