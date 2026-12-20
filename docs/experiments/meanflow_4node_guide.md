# ARVideoFlowMap MeanFlow — ARNOLD 四机（32×H100）实验运行指南

> **适用目标**：使用 ARNOLD 4 机 × 8×H100（32 卡）加速复现论文 `arXiv:2611.31164v1` 的 **Causal Forcing 1.3B + Finite-Difference MeanFlow**（Stage 1 2,000 updates + Stage 2 2,000 updates）。  
> **参考规范**：严格沿用 [`samtok_edit` 四机实验运行指南](https://github.com/Tangent0308/samtok_edit/blob/qwen-image-2.1-v3/docs/05_SAMTokEdit_Qwen21_%E5%9B%9B%E6%9C%BA%E5%AE%9E%E9%AA%8C%E8%BF%90%E8%A1%8C%E6%8C%87%E5%8D%97.md) 的 ARNOLD 编排范式（节点本地 `/tmp` 检出代码与建 venv、绝不在 NAS 上跑代码、原子抢占锁、NAS 写入探针、跨节点 `failure.json` 联动熔断）。  
> **共享工作区与实验输出路径**（严格保持本项目既有路径规范）：
> - 共享工作区根：`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap`
> - 实验输出根：`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/outputs/p2_causal_forcing_meanflow/runs/<ARFM_RUN_ID>/`

---

## 1. 四机（32×H100）加速效果与耗时对比

论文 Appendix C.5 规定 Causal Forcing 教师的 `global_batch_size = 32`：
- **单机 8 卡**：`8 GPUs × micro_bs 1 × grad_accum 4 = 32`（每步串行累积 4 次）；
- **四机 32 卡**：**`32 GPUs × micro_bs 1 × grad_accum 1 = 32`**（零梯度累积，数学等价，且 ZeRO-1 优化器分片至 32 卡显存进一步降到 ~55 GB！）。

| 阶段 | 单机 8×H100（`accum=4`） | **四机 32×H100（`accum=1`）** | 32 卡单卡峰值显存 |
| :--- | :---: | :---: | :---: |
| **Stage 0（Uncertainty Head）** | 复用 P0 已有权重（0 h） | 复用 P0 已有权重（**0 h**） | — |
| **Stage 1（TF MeanFlow, 2,000 步）** | ~28 h（~50 s/step） | **实测 `3.84 h`（`6.75 s/step`）** | 52.9 GB |
| **Stage 2（SF MeanFlow + Drift $n=1$, 2,000 步）** | ~68 h（~122 s/step） | **实测 `9.00 h`（`16.27 s/step`，含 32 步 prompt 预编码）** | 55.2 GB |
| **5s 全量采样（946×5 = 4,720 视频）** | ~1.7 h | **实测 `21 min`（32 卡并发）** | ~20 GB |
| **合计（训练 + 5s 采样）** | ~98 h（~4.1 天） | **实测 `13.3 h`（约 7.4× 加速，已验收 `mf_full_4n_001`）** | — |

---

## 2. 路径隔离与产物目录规范

1. **节点本地 `/tmp`（不写 NAS，防止元数据风暴）**：
   - 检出代码：`/tmp/arflowmap-${ARFM_RUN_ID}-node${NODE}`（自动从 GitHub clone 并 detach 到 40 位 `ARFM_REPO_COMMIT`）；
   - `third_party/`（仅 28 MB）：启动时自动拷贝进节点本地 `/tmp/.../third_party`，Python 导入零 NAS 访问；
   - `assets/`（48 GB）：只读软链至 `/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/assets`；
   - Python 环境：`/tmp/arflowmap-${ARFM_RUN_ID}-node${NODE}-env`（由 `scripts/arnold/setup_env.sh` 调 NAS 上的 `uv` 与 `bytedpypi.byted.org` 安装 `torch 2.8.0+cu128` + `requirements-arnold.txt`）；
   - Inductor 缓存：`/tmp/arflowmap-inductor-$(id -u)`。
2. **共享 NAS 实验产物目录**（`$R = /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/outputs/p2_causal_forcing_meanflow/runs/<ARFM_RUN_ID>`）：
   ```text
   $R/
   ├── bootstrap/
   │   ├── node<i>.claimed/        # 原子目录锁（防 ARNOLD 自动重试覆盖已有日志）
   │   ├── node<i>.log             # 节点完整 stdout+stderr 日志
   │   ├── node<i>.commit.txt      # 实际运行的 40 位 commit SHA
   │   └── node<i>-cuda.txt        # GPU 数量、驱动与冒烟矩阵乘校验结果
   ├── nodes/<i>/
   │   ├── phase                   # 当前阶段: checkout / environment / stage1 / stage2 / eval5s / done
   │   └── failure.json            # 任意节点异常即落盘，其余 3 机 15s 内自动联动终止
   ├── logs/node<i>/
   │   ├── stage1-ranks/           # torchrun --log_dir --tee 3 逐卡日志
   │   ├── stage2-ranks/
   │   └── eval5s-ranks/
   ├── stage1/
   │   ├── stage1_step0250.pt ... stage1_final.pt
   │   ├── train_metrics.jsonl     # ★ 每步实时追加刷新（dev 机可随时 tail 监控）
   │   ├── train_log.json
   │   ├── preview_step*_s*.mp4    # 第 250 / 2000 步 4-NFE 预览视频
   │   └── TRAIN_DONE              # Stage 1 完成握手文件（Stage 2 自动读取 final_ckpt）
   ├── stage2/
   │   ├── stage2_step0250.pt ... stage2_final.pt
   │   ├── train_metrics.jsonl
   │   ├── train_log.json
   │   ├── preview_step*_s*.mp4
   │   └── TRAIN_DONE
   ├── eval_5s/videos/             # 若开启 eval5s 阶段，32 卡并采出的 4,730 条 5s VBench MP4
   └── SUCCESS.json                # node 0 最终成功标记（记录 run_id / commit / ckpt 路径）
   ```

---

## 3. 提单前必做检查（Dev 机）

1. **提交并推送当前代码到 GitHub 分支 `repro/ar-video-flowmap`，锁定 40 位 Commit SHA**：
   ```bash
   git -C /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap rev-parse HEAD
   ```
   将得到的 40 位 SHA 填入预设脚本的 `ARFM_REPO_COMMIT`（确保 4 台机器检出严格一致的代码版本）。
2. **确认 ARNOLD 任务规格**：
   - 资源规格：**4 个 Worker × 8×H100 80GB**（`ARNOLD_WORKER_NUM=4`, `ARNOLD_WORKER_GPU=8`）；
   - 所有 4 台 Worker 使用**完全相同的启动命令**；
   - 每次重试或新实验必须更换唯一的 `ARFM_RUN_ID`（如 `mf_smoke_4n_001` → `mf_full_4n_001`）。

---

## 4. ARNOLD 启动命令（组合粘贴方式）

### 4.1 拼接预设与引导脚本（直接粘贴进 ARNOLD 启动命令框）

在 dev 机把预设配置与 [`scripts/arnold/bootstrap_arnold.sh`](../../scripts/arnold/bootstrap_arnold.sh) 拼接输出后，整段粘贴到 ARNOLD 启动命令框（所有 4 台机器一致）：

```bash
# ① 四机冒烟版（Stage 1 4步 + Stage 2 4步，~10-15 min，首次必跑）
cat /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/settings/meanflow_smoke_4n.sh \
    /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/bootstrap_arnold.sh

# ② 四机全量一键版（Stage 1 2000步 + Stage 2 2000步 + 32卡 5s全量采样，~24.4 h）
cat /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/settings/meanflow_full_4n.sh \
    /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/bootstrap_arnold.sh
```

> **分阶段独立跑 / 断点续训**：
> - 只跑 Stage 1（~7.2 h）：用 [`scripts/arnold/settings/meanflow_stage1_4n.sh`](../../scripts/arnold/settings/meanflow_stage1_4n.sh)（`ARFM_PHASES="stage1"`）；
> - 基于已有 Stage 1 权重单跑 Stage 2 + 5s 采样（~17.2 h）：用 [`scripts/arnold/settings/meanflow_stage2_4n.sh`](../../scripts/arnold/settings/meanflow_stage2_4n.sh)（`ARFM_PHASES="stage2,eval5s"` 并设 `ARFM_STAGE1_CKPT`）；
> - 若某阶段中断，在新 `ARFM_RUN_ID` 下给 `ARFM_STAGE1_ARGS` 或 `ARFM_STAGE2_ARGS` 追加 `--resume <step权重路径>` 即可续训。

### 4.2 单机 8 卡本地等价验证（无需提交 ARNOLD）

```bash
ARFM_RUN_ID="mf_local8_smoke_001" \
ARFM_NNODES=1 ARNOLD_WORKER_HOSTS="127.0.0.1:39247" ARNOLD_WORKER_NUM=1 ARNOLD_WORKER_GPU=8 ARNOLD_ID=0 \
ARFM_PHASES="stage1,stage2" ARFM_LOCAL_REPO_COPY=1 ARFM_USE_EXISTING_VENV=1 ARFM_ENV="/opt/tiger/arflowmap_venv" \
ARFM_STAGE1_ARGS="--updates 4 --global_batch_size 32 --save_every 4 --no_preview" \
ARFM_STAGE2_ARGS="--updates 4 --global_batch_size 32 --save_every 4 --no_preview --prompt_prefetch_steps 4" \
bash /mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/scripts/arnold/bootstrap_arnold.sh
```

---

## 5. Dev 机实时监控与常见故障排查

在 dev 机上设 `R=/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/outputs/p2_causal_forcing_meanflow/runs/<ARFM_RUN_ID>`：

```bash
# 1. 查看 4 台机器当前阶段（checkout / environment / stage1 / stage2 / eval5s / done）
head -n 1 "$R"/nodes/*/phase

# 2. 实时查看最新训练指标（每步自动刷新一行 JSONL）
tail -n 3 "$R"/stage1/train_metrics.jsonl
tail -n 3 "$R"/stage2/train_metrics.jsonl

# 3. 检查是否有任何节点异常熔断
ls -la "$R"/nodes/*/failure.json 2>/dev/null || echo "All nodes healthy"

# 4. 查看最终完成产物清单
cat "$R"/SUCCESS.json
```

| 报错关键词 / 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| `Run already used` / `already started this run`（exit `2`） | 复用了已有的 `ARFM_RUN_ID` 或被 ARNOLD 自动重试拦截 | 保留失败目录备查，换一个新的 `ARFM_RUN_ID` 重提 |
| `Cannot write under ...`（exit `3`） | NAS 目录配额满（即使 `df` 仍有空间） | 清理旧临时视频或扩容 NAS 配额 |
| `Another worker failed` | 跨节点 Watchdog 正常联动退出 | 打开最先生成 `failure.json` 对应节点的 `bootstrap/node<i>.log` 定位真实首因 |
| `Timed out waiting for CUDA` | 容器驱动未挂载或 GPU 未就绪 | 检查 `bootstrap/node<i>-cuda.txt` |
| Rendezvous 卡住 | 4 台机器未同时启动或 `ARNOLD_WORKER_HOSTS` 不一致 | 核对 4 机 `bootstrap/node<i>.log` 打印的 `master=` 地址是否一致 |

---

## 6. 训练完成后：在 Dev 机运行官方 VBench、多样性与 30s 评测

4 机只负责算力密集的训练与 32 卡 5s 视频生成；跑完后在 dev 机直接对 `$R` 产出执行官方评测（与 P0 $\pi$-Flow 完全同口径，直接横向对比 Table 1 & Table 2）：

```bash
export PROJ=/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap
export PY=/opt/tiger/arflowmap_venv/bin/python
export VBPY=/opt/tiger/vbench_venv/bin/python
export PYTHONPATH="$PROJ"
export R="$PROJ/outputs/p2_causal_forcing_meanflow/runs/mf_full_4n_001"

# 1. 5s 8卡并行 16 维度官方 VBench + V-JEPA 2 / VideoMAE 多样性（对齐论文 Table 1: 84.20）
"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench_parallel.py" \
  --video_dir "$R/eval_5s/videos" --output_dir "$R/eval_5s/vbench_16dim"
"$PY" "$PROJ/ar_flowmap/eval/eval_diversity.py" \
  --video_dir "$R/eval_5s/videos" --output_json "$R/eval_5s/diversity_full946.json"

# 2. 30s DeepForcing 16x2 长视频采样 + VBench-Long (对齐论文 Table 2: ΔIQ -6.50, ΔAQ -8.47)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m ar_flowmap.inference.sample_30s_deepforcing \
  --config "$PROJ/configs/p2_causal_forcing_meanflow.yaml" --mode meanflow \
  --ckpt "$R/stage2/stage2_final.pt" \
  --num_prompts 16 --seeds 0 1 --output_dir "$R/eval_30s_16p/videos"
"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench.py" --mode 30s \
  --video_dir "$R/eval_30s_16p/videos" --output_dir "$R/eval_30s_16p/vbench_30s"
```
