# ARNOLD 4-node (32xH100) Full Reproduction Preset: Stage 1 (2000) -> Stage 2 (2000, n=1) -> 5s 946x5 Sampling
# Effective batch size = 32 GPUs x grad_accum 1 = 32 (exact match to arXiv:2611.31164v1 Appendix C.5).
# Expected wall time: Stage 1 ~7.2 h + Stage 2 ~18.5 h + 5s 32-GPU sampling ~0.5 h = ~26 h total.
export ARFM_RUN_ID="mf_full_4n_001"
export ARFM_NNODES=4
export ARFM_PHASES="stage1,stage2,eval5s"
export ARFM_WORKSPACE="/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap"
export ARFM_EXPERIMENT_ROOT="$ARFM_WORKSPACE/outputs/p2_causal_forcing_meanflow"
export ARFM_REPO_URL="https://github.com/Tangent0308/ARFLowMap.git"
export ARFM_REPO_BRANCH="repro/ar-video-flowmap"
export ARFM_REPO_COMMIT="<FILL_40CHAR_COMMIT_SHA>"
export ARFM_STAGE1_ARGS="--updates 2000 --global_batch_size 32 --save_every 250"
export ARFM_STAGE2_ARGS="--updates 2000 --global_batch_size 32 --save_every 250 --prompt_prefetch_steps 32"
export ARFM_EVAL5S_ARGS="--seeds 0 1 2 3 4 --num_steps 4"
