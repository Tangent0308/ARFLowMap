# ARNOLD 4-node (32xH100) Smoke Test Preset: Stage 1 (4 updates) -> Stage 2 (4 updates)
# Expected wall time: ~10-15 min (verifies 4-node NCCL rendezvous, ZeRO-1, TRAIN_DONE handoff, and ckpt I/O).
export ARFM_RUN_ID="mf_smoke_4n_001"
export ARFM_NNODES=4
export ARFM_PHASES="stage1,stage2"
export ARFM_WORKSPACE="/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap"
export ARFM_EXPERIMENT_ROOT="$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow"
export ARFM_REPO_URL="https://github.com/Tangent0308/ARFLowMap.git"
export ARFM_REPO_BRANCH="repro/ar-video-flowmap"
export ARFM_REPO_COMMIT="<FILL_40CHAR_COMMIT_SHA>"
export ARFM_STAGE1_ARGS="--updates 4 --global_batch_size 32 --save_every 4 --no_preview"
export ARFM_STAGE2_ARGS="--updates 4 --global_batch_size 32 --save_every 4 --no_preview --prompt_prefetch_steps 4"
