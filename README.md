# ARVideoFlowMap — AR 视频 FlowMap 蒸馏复现与研究仓库

> **复现论文**：*Analyzing and Improving FlowMap Distillation of Autoregressive Video Models*（Yong-Hyun Park et al., [arXiv:2611.31164v1](https://arxiv.org/abs/2611.31164) · [Project Page](https://enkeejunior1.github.io/ar-video-flowmap/)）  
> **官方代码现状**：论文官方主页标注 `Code, soon`，尚无开源训练与评测代码；本仓库为依据论文正文及附录 C 独立搭建的完整训练、推理、评测与诊断代码库。  
> **仓库维护状态**：当前代码已通过 Git 维护并同步至 [`Tangent0308/ARFLowMap`](https://github.com/Tangent0308/ARFLowMap)（分支 `repro/ar-video-flowmap`）；本地大型权重（48 GB `assets/`）、实验产物（27 GB `outputs/`）与上游只读依赖（`third_party/`）通过 `.gitignore` 留在本地 NAS 目录。

---

## 1. 当前项目进度看板

本仓库当前已完整跑通论文性价比最高的 **Fast-Track P0 主线**（**Causal Forcing 1.3B Chunk-wise AR Teacher + $\pi$-Flow $K=128$ 离散速度策略**），完成了全量 5s VBench、30s DeepForcing 长视频漂移评测以及 9 组 Badcase 机制诊断实验：

| 里程碑 | 状态 | 核心指标 / 产出 | 详细文档 |
| :--- | :---: | :--- | :--- |
| **Phase 0**：环境、资产与 Teacher 32×2 基线核验 | ✅ 已完成 | 8×H100 + PyTorch 2.8 + Hopper FA3 + 10 shards (`2,560` 条潜变量) 校验通过 | [`docs/experiments/experiments_summary.md`](docs/experiments/experiments_summary.md) |
| **Stage 0**：Uncertainty Head（block 10）+ 64-bin 标定 | ✅ 已完成 | 300 步（~16 min），`log_corr = 0.9087`，`mean_u = 0.60–0.62`（论文 `0.61`），Fig. 4/5 对齐 | [`docs/implementation/training_walkthrough.md`](docs/implementation/training_walkthrough.md) |
| **Stage 1**：Teacher-Forcing $\pi$-Flow（64 updates） | ✅ 已完成 | 4.72 h / 56.0 GB，loss `0.1116 → 0.0883`，产出 `stage1_final.pt` | [`docs/implementation/architecture_mapping.md`](docs/implementation/architecture_mapping.md) |
| **Stage 2**：Self-Forcing $\pi$-Flow + Anti-Drifting（$n=5, \gamma=5$） | ✅ 已完成 | 10.34 h / 62.5 GB（ZeRO-1），64 updates，产出 `stage2_final.pt` | [`docs/implementation/training_walkthrough.md`](docs/implementation/training_walkthrough.md) |
| **5s 评测**：Quick-16 对照 + 全量 946×5 官方 16 维 VBench + 多样性 | ✅ 已完成 | **VBench Total `84.16` / Quality `85.16` / Semantic `80.17` / Dynamic `75.0`**；同口径 V-JEPA 2 多样性比 14B DMD 高 **`+12.8%`** | [`docs/experiments/experiments_summary.md`](docs/experiments/experiments_summary.md) |
| **30s 评测**：DeepForcing 16×2 长视频漂移（对齐 Table 2 & 4） | ✅ 已完成 | Stage 1 → 2：**$\Delta\text{IQ}\; -7.51 \to -4.71$ (`+2.80`)**、**$\Delta\text{AQ}\; -10.67 \to -8.07$ (`+2.60`)**、**DD `49.4 → 69.3` (`+19.9`)** | [`docs/experiments/experiments_summary.md`](docs/experiments/experiments_summary.md) |
| **Badcase 深度诊断**：9 组可控机制实验（Exp A/B/C + Exp 1/2/3） | ✅ 已完成 | 坐实 5s/30s 碎屑源于 Stage 2 低噪声步过强引导；验证零重训 `[S2,S2,S2,S1]` 有效；证伪 VAE 溢出与 PC 猜想 | [`docs/experiments/badcase_analysis.md`](docs/experiments/badcase_analysis.md) |
| **MeanFlow 全量复现（4 机 32×H100）**：Stage 1 (2000) + Stage 2 (2000, $n=1$) + 5s/30s 全量评测 | ✅ 已完成 | **5s VBench Total `83.53` / Quality `84.25` / Semantic `80.65`（超 $\pi$-Flow） / V-JEPA 2 `0.1157`**；30s **$\Delta\text{IQ} = -4.50$ / $\Delta\text{AQ} = -8.66$**，总训练耗时 ~13.3 h | [`docs/experiments/experiments_summary.md`](docs/experiments/experiments_summary.md) |
| **下一步迭代**：P0 低噪衰减 $\gamma(\sigma)\to 1$ 重训 / Table 6 消融 / 过滤静态分片提 Dynamic | ⏳ 待执行 | 均已配好独立 YAML 与 CLI 开关（`--disable_antidrift`、`--guidance_mode cfg`） | [`docs/experiments/experiments_summary.md`](docs/experiments/experiments_summary.md) |

---

## 2. 核心方法一分钟速览

> 完整公式推导见 [`docs/method/method_overview.md`](docs/method/method_overview.md)。

传统自回归（AR）视频蒸馏依赖 **14B 双向大教师 + DMD**，训练重且多样性坍塌。本工作仅使用 **1.3B 因果 AR 教师 $v_\phi$** 和纯轨迹忠实的 **$\pi$-Flow（$K=128$ 离散速度策略）**，通过两个**仅作用于教师速度场 $v^\star$** 的正交引导机制，在 `64 + 64 = 128` 次更新内蒸馏出 **4-NFE（推理无 CFG）** 因果视频生成器：

$$v^\star(x_t^i, t \mid c_{\text{hist}}) = v_\phi + (w - 1)\bigl(v_\phi - v_\phi^-\bigr) + (\gamma - 1)\bigl(v_\phi - v_\psi\bigr)$$

1. **Motion-Aware Guidance（$w=5$，Stage 1 & 2 全程开启）**：在冻结教师 block $\ell=10$ 特征上预训练轻量单层帧内 Transformer `UncertaintyHead` 预测逐 patch 不确定度 $u_p$（经 $3\times 3$ 平滑与 7×64 noise bins 归一化），评估 CFG 负分支 $v_\phi^-$ 时在 block 10 施加逐 patch 软跳跃 $z = z_{\text{no-skip}} + u \odot (z_{\text{skip}} - z_{\text{no-skip}})$，精准平滑运动前景的高曲率速度场。
2. **Anti-Drifting Guidance（$\gamma=5$，Stage 2 且 $i > 1$ 开启）**：在线维护从 AR Teacher 初始化的辅助漂移模型 $v_\psi$（每更新 1 步学生，在学生自回归 rollout 上紧跟 $n=5$ 步流匹配更新），将其作为负向分支拉偏教师预测，抑制自回归滚动漂移。
3. **$\pi$-Flow $K=128$ 离散速度策略**：保留 Wan2.1-1.3B 主干不变，仅将最终线性头复制扩展 128 份覆盖 `shift=6` 的 128 个噪声区间；闭式积分通过**单矩阵线性融合**将 128 份投影折叠为 1 次 `bmm`（显存与计算降 128×），推理期每 chunk 固定走 **`128 → 96 → 64 → 32 → 0`（4 NFE，无 CFG）**。

---

## 3. 仓库结构与文档导航

```text
ARVideoFlowMap/
├── README.md                              # 项目交接首页（当前文档）
├── .gitignore                             # 忽略 assets/、outputs/、third_party/、diagnostics/*.png 等大文件
├── pyrightconfig.json                     # IDE Python 类型检查配置
├── configs/
│   ├── p0_causal_forcing_piflow.yaml      # Fast-Track P0 全套超参配置（π-Flow K=128）
│   └── p2_causal_forcing_meanflow.yaml    # P2 MeanFlow 全套超参配置（Finite-Difference + Adaptive Weight）
├── ar_flowmap/                            # 核心算法与训练/推理/评测源码包
│   ├── models/
│   │   ├── causal_wan_hooks.py            # CausalWanFlowWrapper：只读广播 KV-Cache、Packed-TF、block-10 软跳跃 Hook 与额外时间嵌入
│   │   ├── uncertainty_head.py            # 帧内 Transformer UncertaintyHead + 3×3 平滑 + 64-bin 线性插值归一化
│   │   ├── piflow_policy.py               # DiscreteVelocityHead (K=128)、单矩阵融合闭式积分、PiFlowStudent 4-NFE 采样
│   │   └── meanflow_policy.py             # 零初始化目标时间嵌入 TargetTimeEmbedding + MeanFlowStudent 4-NFE 确定性采样
│   ├── guidance/
│   │   └── guided_teacher.py              # GuidedARTeacher：Eq.(1) Motion-Aware + Eq.(2) Anti-Drifting 统一接口
│   ├── losses/
│   │   ├── piflow_loss.py                 # Eq.(4) π-Flow LSD 损失 + 附录 C.4 在线 Drift Model 逐 chunk 损失
│   │   └── meanflow_loss.py               # 附录 C.2/C.5 有限差分 MeanFlow 损失 + 自适应加权 + Stage 2 确定性跳跃源状态
│   ├── trainers/
│   │   ├── train_uncertainty.py           # Stage 0：UncertaintyHead 训练 + 64-bin 标定 + Fig.4/5 诊断
│   │   ├── stage1_piflow.py               # Stage 1：Teacher-Forcing π-Flow 8卡 DDP 训练（64 updates）
│   │   ├── stage2_piflow.py               # Stage 2：Self-Forcing π-Flow + Drift Model 8卡 ZeRO-1 训练（64 updates）
│   │   ├── stage1_meanflow.py             # Stage 1：Teacher-Forcing MeanFlow 8卡 DDP 训练（2,000 updates）
│   │   └── stage2_meanflow.py             # Stage 2：Self-Forcing MeanFlow + Drift Model (n=1) 8卡 ZeRO-1 训练（2,000 updates）
│   ├── inference/
│   │   ├── sample_piflow.py               # 5s 分布式采样（支持 piflow / meanflow / dmd / teacher 四模式同条件对比）
│   │   └── sample_30s_deepforcing.py      # 30s Deep Forcing 长视频分布式采样（支持 piflow / meanflow / dmd）
│   ├── eval/
│   │   ├── eval_vbench.py                 # 5s VBench 与 30s 16-clip VBench-Long (ΔIQ / ΔAQ)
│   │   ├── eval_vbench_parallel.py        # 8 卡并行跑全部 16 维度官方 VBench 并聚合总分
│   │   ├── eval_diversity.py              # V-JEPA 2 & VideoMAE 跨 5-seed 成对余弦/L2 多样性评测
│   │   └── compare_side_by_side.py        # 5s / 30s 关键帧拼图工具
│   └── utils/
│       ├── sdpa_patch.py                  # Hopper cuDNN FA3 强制启用 + shift=6 时间网格工具
│       └── data.py                        # Wan_datasets tar 分片懒加载器、Prompt 加载、umT5 / VAE 封装
├── scripts/
│   ├── arnold/                            # ★ ARNOLD 4 机 (32×H100) 编排脚本：bootstrap / run / setup_env + 4 套 presets
│   ├── run_p0_all.sh                      # π-Flow Stage 0 → Stage 1 → Stage 2 → 5s 采样与评测一键脚本
│   ├── run_meanflow_all.sh                # MeanFlow 单机 8 卡 Stage 1 → Stage 2 → 5s/30s 采样与评测一键脚本
│   ├── make_extra_cases.py                # 生成三路同步对比 MP4 与关键帧拼图
│   └── push_to_feishu.py                  # 同步 docs/experiments/feishu_report_draft.md 到飞书 Wiki
├── requirements-arnold.txt                # ARNOLD 节点本地 venv 依赖锁表（Python 3.11 + PyTorch 2.8+cu128）
├── tests/
│   └── test_meanflow_smoke.py             # MeanFlow ODE 收敛、第 0 步恒等性、梯度流与 Stage 2 跳跃单测
├── diagnostics/                           # 5 个 Badcase 机制验证脚本（.py 纳入 Git，生成 PNG 本地保留）
├── docs/                                  # ★ 规范分类的技术文档中心（总索引见 docs/README.md）
│   ├── README.md                          # 文档目录与按角色阅读路线
│   ├── method/
│   │   ├── method_overview.md             # 方法原理精讲
│   │   └── reproduction_plan.md           # 完整复现规划、上游调研与全量超参表
│   ├── implementation/
│   │   ├── architecture_mapping.md        # 论文公式 ↔ 代码文件/行号对照手册
│   │   └── training_walkthrough.md        # 从回车启动到模型落盘的逐行源码精讲
│   └── experiments/
│       ├── experiments_summary.md         # 实验全景台账、量化指标与下一步 Roadmap
│       ├── badcase_analysis.md            # Badcase 深度分析与 9 组对照实验报告
│       ├── meanflow_4node_guide.md        # ★ MeanFlow ARNOLD 4 机 (32×H100) 运行与监控指南
│       └── feishu_report_draft.md         # 飞书汇报图文草稿
├── third_party/                           # 上游只读仓库（.gitignore 忽略，版本锁定见第 6 节）
├── assets/                                # 本地大资产（48 GB，.gitignore 忽略）：权重、tar 数据、prompts
└── outputs/                               # 本地实验产物（27 GB，.gitignore 忽略）：ckpt、视频、评测 JSON
```

---

## 4. 核心实验结果速览

### 4.1 5s 生成：全量官方 16 维 VBench（946×5）与 Quick-16 多样性对照

| 模型（Causal Forcing Base, 4-NFE 无 CFG） | 口径 | 教师 | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | V-JEPA 2 Cos ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AR Teacher, CFG (32×2) | 论文 Table 1 | — | 84.46 | 85.11 | 81.86 | 77.8 | 0.0882 |
| Causal Forcing DMD† | 论文 Table 1 | 14B 双向 | 84.74 | 85.41 | 82.02 | 83.9 | 0.0745 |
| Ours ($\pi$-Flow) | 论文 Table 1 | 1.3B AR | **84.76** | **85.83** | **80.46** | **88.3** | **0.0964** |
| Ours (MeanFlow) | 论文 Table 1 | 1.3B AR | 84.20 | 84.80 | **81.80** | 69.7 | 0.0842 |
| **Ours Stage 2 $\pi$-Flow（本机 P0 复现）** | **本机 946×5** | **1.3B AR** | **84.16** | **85.16** | 80.17 | **75.0** | **0.1156** *(Quick-16 较 14B DMD +12.8%)* |
| **Ours Stage 2 MeanFlow（本机 P2 四机复现）** | **本机 946×5** | **1.3B AR** | **83.53** | **84.25** | **80.65** | 60.3 | **0.1157** *(高多样性无坍塌)* |

### 4.2 30s 长视频抗漂移：DeepForcing KV-Cache（16×2，对齐 Table 2 & 4）

| 模型（30s, 16-clip VBench-Long） | DD ↑ | AQ ↑ | IQ ↑ | $\Delta\text{IQ}$ ↑ (越近 0 越好) | $\Delta\text{AQ}$ ↑ (越近 0 越好) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ours Stage 1 $\pi$-Flow（无抗漂移） | 49.4 | 57.53 | 63.55 | −7.51 | −10.67 |
| **Ours Stage 2 $\pi$-Flow（本机 P0 完整版）** | **69.3 (+19.9)** | **59.02** | **66.91 (+3.36)** | **−4.71 (+2.80)** | **−8.07 (+2.60)** |
| **Ours Stage 2 MeanFlow（本机 P2 四机完整版）** | 25.6 | 58.93 | 65.92 | **−4.50** | −8.66 |
| Official CF DMD†（14B 同口径） | 84.2 | 62.60 | 71.88 | −2.19 | −3.70 |

> 完整 16 维度明细、Quick-16 三模型对比、偏差归因以及 9 组 Badcase 机制验证（含零重训 `[S2,S2,S2,S1]` 消除颗粒碎屑的发现）详见 [`docs/experiments/experiments_summary.md`](docs/experiments/experiments_summary.md) 与 [`docs/experiments/badcase_analysis.md`](docs/experiments/badcase_analysis.md)。

---

## 5. 快速上手（环境与常用命令）

### 5.1 运行环境
- **训练 / 推理 / 多样性评测虚拟环境**：`/opt/tiger/arflowmap_venv/bin/python`（PyTorch `2.8.0+cu128`）
- **官方 VBench 评测虚拟环境**：`/opt/tiger/vbench_venv/bin/python`
- **推荐通用环境变量**：
  ```bash
  export PROJ=/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap
  export PY=/opt/tiger/arflowmap_venv/bin/python
  export VBPY=/opt/tiger/vbench_venv/bin/python
  export PYTHONPATH="$PROJ"
  export NCCL_DEBUG=WARN
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  ```

### 5.2 三阶段端到端训练（单机 8×H100）
```bash
# 方式 A：直接运行一键脚本（π-Flow 或 MeanFlow）
bash "$PROJ/scripts/run_p0_all.sh"          # π-Flow Stage 0 -> Stage 1 -> Stage 2 -> 评测
bash "$PROJ/scripts/run_meanflow_all.sh"    # MeanFlow Stage 1 (2000) -> Stage 2 (2000, n=1) -> 5s/30s 评测（复用 Stage 0）

# 方式 B：按阶段独立运行
# Stage 0: Uncertainty Head + 64-bin 标定 (~16 min)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.train_uncertainty \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" --steps 300 --calib_videos 64

# Stage 1: Teacher-Forcing π-Flow (~4.7 h)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage1_piflow \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" \
  --uncertainty_ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"

# Stage 2: Self-Forcing π-Flow + Anti-Drifting (~10.3 h；支持 --disable_antidrift / --guidance_mode cfg 消融)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage2_piflow \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" \
  --stage1_ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt" \
  --uncertainty_ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"
```

### 5.3 5s / 30s 推理、VBench 与 Badcase 诊断
```bash
# 5s 4-NFE 采样（--mode 支持 piflow | dmd | teacher）
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.inference.sample_piflow \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" --mode piflow \
  --ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt" \
  --prompt_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt" \
  --vbench_names_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension.txt" \
  --seeds 0 1 2 3 4 --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos"

# 8 卡并行 16 维度官方 VBench + V-JEPA 2 / VideoMAE 多样性评测
"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench_parallel.py" \
  --video_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos" \
  --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/vbench_16dim"
"$PY" "$PROJ/ar_flowmap/eval/eval_diversity.py" \
  --video_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos" \
  --output_json "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/diversity_full946.json"

# 30s DeepForcing 长视频推理与 VBench-Long (ΔIQ / ΔAQ)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m ar_flowmap.inference.sample_30s_deepforcing \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" --mode piflow \
  --ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt" \
  --num_prompts 16 --seeds 0 1 --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_30s_16p/ours_stage2_piflow"
"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench.py" --mode 30s \
  --video_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_30s_16p/ours_stage2_piflow" \
  --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_30s_16p/vbench_ours_stage2_piflow"

# 复现 Badcase 诊断实验（如 4-NFE 步级因果互换 Exp 1）
"$PY" "$PROJ/diagnostics/exp1_5s_mechanism_verify.py"
```

---

## 6. 上游依赖与大资产清单（本地未纳入 Git）

新环境重建时按以下版本拉取 `third_party/` 与 `assets/`：

| 目录 | 上游仓库 / HuggingFace 资产 | 当前锁定版本 / 规模 |
| :--- | :--- | :--- |
| `third_party/Causal-Forcing` | [`thu-ml/Causal-Forcing`](https://github.com/thu-ml/Causal-Forcing) | commit `4a35c2b`（无本地修改） |
| `third_party/DeepForcing` | [`cvlab-kaist/DeepForcing`](https://github.com/cvlab-kaist/DeepForcing) | commit `ea9961a`（无本地修改） |
| `third_party/Self-Forcing` | [`guandeh17/Self-Forcing`](https://github.com/guandeh17/Self-Forcing) | commit `33593df`（无本地修改） |
| `assets/wan_models/Wan2.1-T2V-1.3B` | [`Wan-AI/Wan2.1-T2V-1.3B`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | `Wan2.1_VAE.pth` + `umT5-XXL` |
| `assets/checkpoints/causal_forcing/chunkwise` | [`zhuhz22/Causal-Forcing`](https://huggingface.co/zhuhz22/Causal-Forcing) | `ar_diffusion.pt`（1.3B 教师）+ `causal_forcing.pt`（14B DMD 基线） |
| `assets/datasets/wan_14b_shards` | [`worstcoder/Wan_datasets`](https://huggingface.co/datasets/worstcoder/Wan_datasets) | `shard-00000`–`00009.tar`（共 2,560 条 480p 合成潜变量 + `embed.pt`） |
| `assets/prompts` | [`gdhe17/Self-Forcing`](https://huggingface.co/gdhe17/Self-Forcing) | `vidprom_filtered_extended.txt`（248,221 条）+ `wan_neg_embed.pt` |
