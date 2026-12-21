#!/usr/bin/env bash
# Node-local virtual environment bootstrap & CUDA readiness check for ARNOLD workers.
# Mirrors the samtok_edit ARNOLD cluster pattern: builds venv under /tmp (never on NAS),
# uses NAS uv binary (or bootstraps uv), installs PyTorch 2.8.0+cu128 + requirements-arnold.txt,
# and verifies GPU visibility & imports before launching torchrun.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${ARFM_ENV:?ARFM_ENV must be set (node-local venv path, e.g. /tmp/arflowmap-<run>-node0-env)}"

ARFM_PYTHON="${ARFM_PYTHON:-/usr/bin/python3.11}"
ARFM_UV_BIN="${ARFM_UV_BIN:-/mnt/bn/strategy-mllm-train/user/tanyue/uv}"
ARFM_PIP_INDEX="${ARFM_PIP_INDEX:-https://bytedpypi.byted.org/simple/}"
ARFM_USE_EXISTING_VENV="${ARFM_USE_EXISTING_VENV:-0}"
ARFM_CUDA_DIAG="${ARFM_CUDA_DIAG:-${ARFM_ENV}-cuda.txt}"
ARFM_CUDA_READY_TIMEOUT="${ARFM_CUDA_READY_TIMEOUT:-600}"
ARFM_CUDA_READY_INTERVAL="${ARFM_CUDA_READY_INTERVAL:-15}"
EXPECTED_GPUS="${ARNOLD_WORKER_GPU:-8}"

if [[ "$ARFM_USE_EXISTING_VENV" == "1" ]]; then
  if [[ ! -x "$ARFM_ENV/bin/python" ]]; then
    echo "[setup_env] ERROR: ARFM_USE_EXISTING_VENV=1 but $ARFM_ENV/bin/python not found" >&2
    exit 1
  fi
  echo "[setup_env] Reusing existing venv: $ARFM_ENV"
else
  # Resolve uv binary (prefer shared NAS binary; fall back to PATH or pip bootstrap)
  UV=""
  if [[ -x "$ARFM_UV_BIN" ]]; then
    UV="$ARFM_UV_BIN"
  elif command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
  else
    UV_BOOT="${ARFM_ENV}-uvboot"
    "$ARFM_PYTHON" -m venv "$UV_BOOT"
    "$UV_BOOT/bin/pip" install -q --index-url "$ARFM_PIP_INDEX" "uv==0.9.11"
    UV="$UV_BOOT/bin/uv"
  fi
  echo "[setup_env] Using uv: $UV ($("$UV" --version))"

  if [[ ! -f "$ARFM_ENV/pyvenv.cfg" ]]; then
    "$UV" venv --python "$ARFM_PYTHON" --no-python-downloads "$ARFM_ENV"
  fi

  export UV_LINK_MODE=copy
  echo "[setup_env] Installing PyTorch 2.8.0+cu128 & cluster dependencies into $ARFM_ENV ..."
  "$UV" pip install --python "$ARFM_ENV/bin/python" \
    --index-url "$ARFM_PIP_INDEX" \
    --torch-backend cu128 \
    "torch==2.8.0" "torchvision==0.23.0"

  "$UV" pip install --python "$ARFM_ENV/bin/python" \
    --index-url "$ARFM_PIP_INDEX" \
    -r "$REPO_ROOT/requirements-arnold.txt"
fi

VENV_PY="$ARFM_ENV/bin/python"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/third_party/Causal-Forcing${PYTHONPATH:+:$PYTHONPATH}"

echo "[setup_env] Verifying Python packages & core ARVideoFlowMap imports ..."
"$VENV_PY" -c '
import sys, torch, torchvision, diffusers, transformers, accelerate, omegaconf, einops, av, imageio, easydict, matplotlib
from ar_flowmap.models.meanflow_policy import MeanFlowStudent, TargetTimeEmbedding
from ar_flowmap.losses.meanflow_loss import compute_meanflow_chunk_loss
import ar_flowmap.trainers.stage1_piflow
import ar_flowmap.trainers.stage2_piflow_dmd
import ar_flowmap.models.bidir_wan_score
import ar_flowmap.trainers.stage1_meanflow
import ar_flowmap.trainers.stage2_meanflow
import ar_flowmap.inference.sample_piflow
print(
    f"[setup_env] OK | py={sys.version.split()[0]} torch={torch.__version__} "
    f"cuda={torch.version.cuda} diffusers={diffusers.__version__} "
    f"transformers={transformers.__version__}"
)
assert torch.__version__.startswith("2.8."), f"Unexpected torch version: {torch.__version__}"
'

echo "[setup_env] Polling CUDA readiness (expect >= ${EXPECTED_GPUS} GPUs, timeout=${ARFM_CUDA_READY_TIMEOUT}s) ..."
"$VENV_PY" - "$EXPECTED_GPUS" "$ARFM_CUDA_READY_TIMEOUT" "$ARFM_CUDA_READY_INTERVAL" "$ARFM_CUDA_DIAG" <<'PYEOF'
import os, subprocess, sys, time, torch

expected = int(sys.argv[1])
timeout = int(sys.argv[2])
interval = int(sys.argv[3])
diag_path = sys.argv[4]

t0 = time.time()
last_err = ""
while True:
    try:
        avail = torch.cuda.is_available()
        cnt = torch.cuda.device_count() if avail else 0
        if avail and cnt >= expected:
            names = [torch.cuda.get_device_name(i) for i in range(cnt)]
            x = torch.ones((64, 64), device="cuda:0")
            _ = (x @ x).sum().item()
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,driver_version", "--format=csv"],
                capture_output=True, text=True, check=False,
            ).stdout
            os.makedirs(os.path.dirname(os.path.abspath(diag_path)), exist_ok=True)
            with open(diag_path, "w", encoding="utf-8") as f:
                f.write(f"CUDA READY | count={cnt} expected={expected} elapsed={time.time()-t0:.1f}s\n")
                f.write("\n".join(names) + "\n\n" + smi)
            print(f"[setup_env] CUDA READY: {cnt}x {names[0]} (diag -> {diag_path})", flush=True)
            sys.exit(0)
        last_err = f"cuda_available={avail}, device_count={cnt}, expected={expected}"
    except Exception as exc:
        last_err = repr(exc)

    elapsed = time.time() - t0
    if elapsed >= timeout:
        print(f"[setup_env] ERROR: CUDA readiness timed out after {elapsed:.1f}s: {last_err}", file=sys.stderr, flush=True)
        sys.exit(1)
    print(f"[setup_env] Waiting for CUDA ({elapsed:.0f}s/{timeout}s): {last_err}", flush=True)
    time.sleep(interval)
PYEOF
