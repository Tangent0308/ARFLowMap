# ARNOLD 4-node (32xH100) Stage 1 Only Preset: Teacher-Forcing MeanFlow (2000 updates, ~7.2 h)
export ARFM_RUN_ID="mf_s1_4n_001"
export ARFM_NNODES=4
export ARFM_PHASES="stage1"
export ARFM_WORKSPACE="/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap"
export ARFM_EXPERIMENT_ROOT="$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow"
export ARFM_REPO_URL="https://github.com/Tangent0308/ARFLowMap.git"
export ARFM_REPO_BRANCH="repro/ar-video-flowmap"
export ARFM_REPO_COMMIT="<FILL_40CHAR_COMMIT_SHA>"
export ARFM_STAGE1_ARGS="--updates 2000 --global_batch_size 32 --save_every 250"
