# ARNOLD 4-node (32xH100) Stage 2 + 5s Sampling Preset: Self-Forcing MeanFlow + Anti-Drifting (2000 updates, ~19 h)
# Requires a completed Stage 1 checkpoint via ARFM_STAGE1_CKPT.
export ARFM_RUN_ID="mf_s2_4n_001"
export ARFM_NNODES=4
export ARFM_PHASES="stage2,eval5s"
export ARFM_WORKSPACE="/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap"
export ARFM_EXPERIMENT_ROOT="$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow"
export ARFM_STAGE1_CKPT="$ARFM_EXPERIMENT_ROOT/runs/mf_s1_4n_001/stage1/stage1_final.pt"
export ARFM_REPO_URL="https://github.com/Tangent0308/ARFLowMap.git"
export ARFM_REPO_BRANCH="repro/ar-video-flowmap"
export ARFM_REPO_COMMIT="<FILL_40CHAR_COMMIT_SHA>"
export ARFM_STAGE2_ARGS="--updates 2000 --global_batch_size 32 --save_every 250 --prompt_prefetch_steps 32"
export ARFM_EVAL5S_ARGS="--seeds 0 1 2 3 4 --num_steps 4"
