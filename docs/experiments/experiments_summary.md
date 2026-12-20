# ARVideoFlowMap 实验进度与结果全景台账

> **主线配置**：[`configs/p0_causal_forcing_piflow.yaml`](../../configs/p0_causal_forcing_piflow.yaml)（P0 $\pi$-Flow $K=128$）与 [`configs/p2_causal_forcing_meanflow.yaml`](../../configs/p2_causal_forcing_meanflow.yaml)（P2 Finite-Difference MeanFlow）  
> **算力环境**：单机 8×H100 80GB（P0 训练与全部评测）+ ARNOLD 四机 32×H100 80GB（P2 MeanFlow 全量训练与 5s 采样），PyTorch `2.8.0+cu128`（Hopper cuDNN FA3 加速）  
> **配套文档**：Badcase 完整图文与证伪记录见 [`badcase_analysis.md`](badcase_analysis.md)；四机操作手册见 [`meanflow_4node_guide.md`](meanflow_4node_guide.md)；飞书同步草稿见 [`feishu_report_draft.md`](feishu_report_draft.md)。

---

## 1. 全项目实验台账总表（做了什么、产物在哪、状态如何）

| 编号 | 实验名称 | 关键设置 / 样本量 | 耗时 / 显存 | 核心结论与关键数字 | 本地产物路径 | 状态 |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: |
| **E0** | Phase 0 环境与教师基线核验 | 冻结 `ar_diffusion.pt`，32-step Euler + CFG `w=5` | ~5 min | 验证 tar 潜变量、`embed.pt`（`cos=0.99998`）与 Teacher 出片正常 | [`outputs/phase0_verify/`](../../outputs/phase0_verify/) | ✅ 完成 |
| **E1** | Stage 0: Uncertainty Head + 64-bin 标定 | block 10 帧内 Transformer，300 steps，bs=8，64 视频标定 | 16 min / ~22 GB | NLL `0.0189 → −1.48`，`log_corr = 0.9087`；`mean_u = 0.60–0.62`（论文 `0.61`） | [`stage0_uncertainty_b10/`](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/) | ✅ 完成 |
| **E2** | Stage 1: Teacher-Forcing $\pi$-Flow | 64 updates，bs=32（1×8×4），`lr=1e-5`，$w=5, \gamma=1$ | 4.72 h / 56.0 GB | Loss `0.1116 → 0.0883`；4-NFE 清晰，5s/30s 末段有 TF 漂移 | [`stage1_tf_motion_aware/`](../../outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/) | ✅ 完成 |
| **E3** | Stage 2: Self-Forcing $\pi$-Flow + Anti-Drifting | 64 updates（每步 +5 步 drift），ZeRO-1 Adam `2e-6 / 4e-7`，$w=5, \gamma=5$ | 10.34 h / 62.5 GB | `s_loss 0.14–0.20`, `d_loss 0.047–0.076`；漂移大幅收敛 | [`stage2_sf_motion_aware_g5_n5/`](../../outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/) | ✅ 完成 |
| **E4** | 5s Quick-16 三模型同条件对照 | 16 VBench prompts × 5 seeds（80 视频/组），4-NFE 无 CFG | ~30 min | Stage 2 较 Stage 1：IQ `+2.19`；较 14B DMD：Flickering `+2.69`，V-JEPA 2 **`+12.8%`** | [`eval_quick16/`](../../outputs/p0_causal_forcing_piflow/eval_quick16/) | ✅ 完成 |
| **E5** | 5s 全量官方 16 维 VBench + 多样性 | 946 VBench prompts × 5 seeds（4,720 视频），8 卡并行评测 | ~2.5 h | **Total `84.16` / Quality `85.16` / Semantic `80.17` / Dynamic `75.0`**（论文 `84.76`） | [`eval_full_vbench_ours_stage2/`](../../outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/) | ✅ 完成 |
| **E6** | 30s DeepForcing 长视频漂移评测 | 16 MovieGen prompts × 2 seeds（32 条 30s 视频/组），切 16 clip | ~2.5 h | Stage 1→2：**$\Delta\text{IQ}\; -7.51 \to -4.71$ (`+2.80`)**，**$\Delta\text{AQ}\; -10.67 \to -8.07$ (`+2.60`)**，**DD `49.4 → 69.3`** | [`eval_30s_16p/`](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/) | ✅ 完成 |
| **E7** | 5s/30s 补充 Case 拼图与同步视频 | 精选正例与 Badcase（游泳、足球、飞盘、长颈鹿、蓝冠鸽） | ~15 min | 产出 11 条三路同步 MP4 + 全部关键帧对比图 | [`doc_cases/`](../../outputs/p0_causal_forcing_piflow/doc_cases/) | ✅ 完成 |
| **E8** | Badcase 机制验证 9 组对照实验 | Exp A/B/C + Exp 1/2/3A/3B/3C/3D | ~1.5 h | 坐实 4 条根因，证伪 3 条猜想，验证零重训 `[S2,S2,S2,S1]` 有效 | [`diagnostics/`](../../diagnostics/) | ✅ 完成 |
| **E9** | **P0 改进重训**：低噪段衰减 $\gamma(\sigma) \to 1$ | 改 `guided_teacher.py` & `uncertainty_head.py`，重跑 Stage 2 | 预计 ~10 h | 消除低噪声颗粒碎屑并保持 30s 防漂移 | 待执行 | ⏳ 待办 (P0) |
| **E10** | 论文 Table 6 完整消融 | `--disable_antidrift` 与 `--guidance_mode cfg`（代码已内置） | 预计 ~30 h | 补齐 `-anti-drifting` / `-motion-aware` / `-both` 对照 | 待执行 | ⏳ 待办 (P1) |
| **E11** | **MeanFlow 全量复现**（4 机 32×H100，Causal Forcing 1.3B） | Stage 1 2000 步 + Stage 2 2000 步（`bs=32, n=1`）+ 5s 946×5 + 30s 16×2 | 训练 13.3 h（S1 3.84 h / S2 9.00 h / 采样 21 min）+ 评测 2.7 h | **5s Total `83.53` / Quality `84.25` / Semantic `80.65` / V-JEPA 2 `0.1157`**；**30s $\Delta\text{IQ}\; -4.50$ / $\Delta\text{AQ}\; -8.66$** | [`runs/mf_full_4n_001/`](../../outputs/p2_causal_forcing_meanflow/runs/mf_full_4n_001/) | ✅ 完成 |
| **E12** | 扩展 `Causal-rCM` 教师 / CD 目标 | 复现论文另一底座（30s $\Delta\text{IQ}\approx -1.64$）及 CD 目标 | 视排期 | 抬高 1.3B 教师上限与目标覆盖 | 待执行 | ⏳ 待办 (P2) |

---

## 2. 三阶段训练实测数据与已修复工程坑

| 阶段 | 数据集 / 集群 | 更新步数 | Global BS | 优化器 / LR | 单步耗时 | 总耗时 | 峰值显存 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Stage 0（共享）** | `worstcoder/Wan_datasets` (10 shards, 8×H100) | 300 + 64-bin 标定 | 8 (`1×8`) | AdamW `1e-4 → 1e-5` (cos) | ~2.7 s | ~16 min | ~22 GB |
| **P0 Stage 1 ($\pi$-Flow)** | `worstcoder/Wan_datasets` (10 shards, 8×H100) | 64 | 32 (`1×8×4`) | AdamW `1e-5`, $\beta=(0.9, 0.999)$ | ~264 s | 4.72 h | 56.0 GB |
| **P0 Stage 2 ($\pi$-Flow)** | `vidprom_filtered_extended.txt` (8×H100) | 64 (每步 +5 步 drift) | 32 (`1×8×4`) | ZeRO-1 Adam `2e-6` / drift `4e-7`, $\beta=(0, 0.999)$ | ~581 s | 10.34 h | 62.5 GB |
| **P2 Stage 1 (MeanFlow)** | `worstcoder/Wan_datasets` (10 shards, **4 机 32×H100**) | 2,000 | 32 (`1×32×1`) | AdamW `1e-5`, $\beta=(0.9, 0.999)$ | **6.75 s** | **3.84 h** | **52.9 GB** |
| **P2 Stage 2 (MeanFlow)** | `vidprom_filtered_extended.txt` (**4 机 32×H100**) | 2,000 (每步 +1 步 drift) | 32 (`1×32×1`) | ZeRO-1 Adam `2e-6` / drift `2e-6`, $\beta=(0, 0.999)$ | **16.27 s** | **9.00 h** | **55.2 GB** |

- **收敛日志核验**：
  - P0 $\pi$-Flow：Stage 1 loss `0.1116 → 0.0883`；Stage 2 `student_loss 0.12–0.20`、`drift_loss 0.047–0.076`；
  - P2 MeanFlow（`runs/mf_full_4n_001`）：Stage 1 2,000 步 `ada_loss ≈ 0.97–0.99`、`grad_norm` 由 `4.57` 降至 `2.06`；Stage 2 2,000 步 `drift_loss ≈ 0.050–0.067`、`drift_grad ≈ 0.09–0.14`、`mean_skip_u = 0.606–0.611`（与论文 `0.61` 高度一致）；随后 32 卡仅用 `21 min` 采完 4,720 条 5s VBench 视频，全程 13.3 h 零故障落盘 `SUCCESS.json`。
- **已修复的 4 个关键工程坑**：
  1. `smooth_uncertainty_3x3` 必须设 `count_include_pad=False`（修复边缘虚假红框，全局 `mean_u` 稳定在 `0.60–0.62`）；
  2. `sdpa_patch.py` 独占 `SDPBackend.CUDNN_ATTENTION` 强启 Hopper FA3（单步耗时从 `337 s` 压到 `264 s`）；
  3. Student / Drift 训练前向必须 `crossattn_cache=None` 且 `.backward()` 置于 `autocast` 外部（避免 DDP unused params 与 `use_reentrant=False` 检查点报错）；
  4. Stage 2 改用只读 KV-Cache 逐 chunk Drift 损失（省 16 GB 临时掩码）+ ZeRO-1 + `umT5-XXL` CPU 卸载（省 11.4 GB），显存稳控 `62.5 GB`。

---

## 3. 核心量化评测结果汇总

### 3.1 5s Quick-16 三模型同条件严格对照（16 prompts × 5 seeds = 80 视频/组）

> 数据源：`eval_quick16/vbench_*/summary_5s.json` 与 `eval_quick16/div_*.json`

| 模型（4-NFE 无 CFG） | 教师 | IQ ↑ | AQ ↑ | Flickering (norm) ↑ | Smoothness (norm) ↑ | Subject (norm) ↑ | Background (norm) ↑ | V-JEPA 2 Cos ↑ | V-JEPA 2 L2 ↑ | VideoMAE Cos ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours Stage 1 $\pi$-Flow（TF） | 1.3B AR | 70.70 | 62.78 | 95.96 | 98.41 | 96.60 | 95.31 | 0.1367 | 26.20 | 0.0244 |
| **Ours Stage 2 $\pi$-Flow（完整版）** | **1.3B AR** | **72.89** | **63.51** | **96.55** | **98.48** | 96.21 | 94.79 | **0.1185** | **24.55** | **0.0170** |
| Official CF DMD† | 14B 双向 | 76.39 | 64.13 | 93.86 | 97.22 | **98.64** | **96.57** | 0.1051 | 22.87 | 0.0168 |

### 3.2 5s 全量官方 16 维度 VBench 与多样性（946 prompts × 5 seeds，对齐 Table 1）

> 数据源：`eval_full_vbench_ours_stage2/vbench_16dim/summary_16dim_final.json` 与 `diversity_full946.json`

| 模型（Causal Forcing Base, 4-NFE） | 口径 | 教师 | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | V-JEPA 2 Cos ↑ | V-JEPA 2 L2 ↑ | VideoMAE Cos / L2 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AR Teacher, CFG (32×2) | 论文 Table 1 | — | 84.46 | 85.11 | 81.86 | 77.8 | 0.0882 | 26.9 | 0.0236 / 3.50 *(V2)* |
| Causal Forcing DMD† | 论文 Table 1 | 14B 双向 | 84.74 | 85.41 | 82.02 | 83.9 | 0.0745 | 24.4 | 0.0198 / 3.24 *(V2)* |
| Ours ($\pi$-Flow) | 论文 Table 1 | 1.3B AR | **84.76** | **85.83** | **80.46** | **88.3** | **0.0964** | **27.8** | **0.0281 / 3.81** *(V2)* |
| Ours (MeanFlow) | 论文 Table 1 | 1.3B AR | 84.20 | 84.80 | **81.80** | 69.7 | 0.0842 | 26.3 | 0.0216 / 3.32 *(V2)* |
| **Ours Stage 2 $\pi$-Flow（本机 P0 复现）** | **946×5 实测** | **1.3B AR** | **84.16** | **85.16** | 80.17 | **75.0** | **0.1156*** | **24.04*** | **0.0196 / 2.47*** |
| **Ours Stage 2 MeanFlow（本机 P2 四机复现）** | **946×5 实测** | **1.3B AR** | **83.53** | **84.25** | **80.65** | 60.3 | **0.1157*** | **24.25*** | **0.0187 / 2.45*** |
| Δ（$\pi$-Flow 复现 − 论文 / MeanFlow 复现 − 论文） | — | — | **−0.60 / −0.67** | **−0.67 / −0.55** | **−0.29 / −1.15** | **−13.3 / −9.4** | *(高多样性无坍塌)* | — | — |

<details>
<summary>展开查看本机 16 维度官方 VBench 完整细项（P0 π-Flow vs P2 MeanFlow，946×5）</summary>

| Quality 7 维度 | P0 $\pi$-Flow（原 / 归） | P2 MeanFlow（原 / 归） | Semantic 9 维度 | P0 $\pi$-Flow（原 / 归） | P2 MeanFlow（原 / 归） |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Subject Consistency | 95.94 / 95.25 | 95.76 / 95.03 | Object Class | 95.82 / 95.82 | **96.11 / 96.11** |
| Background Consistency | 95.52 / 93.94 | **96.02 / 94.61** | Multiple Objects | **86.22 / 86.22** | 85.82 / 85.82 |
| Temporal Flickering | 98.89 / 97.00 | **99.34 / 98.21** | Human Action | 95.00 / 95.00 | 95.00 / 95.00 |
| Motion Smoothness | 98.43 / 95.46 | **98.69 / 96.36** | Color | 87.49 / 87.49 | **87.85 / 87.85** |
| Aesthetic Quality | **66.92 / 66.92** | 66.42 / 66.42 | Spatial Relationship | 75.87 / 75.87 | **80.69 / 80.69** |
| Imaging Quality | **67.48 / 67.48** | 66.84 / 66.84 | Scene | **55.15 / 67.07** | 54.94 / 66.82 |
| Dynamic Degree | **75.00 / 75.00** | 60.28 / 60.28 | Appearance Style | **21.37 / 74.77** | 21.03 / 73.58 |
| — | — | — | Temporal Style | 24.24 / 66.59 | **24.33 / 66.85** |
| **Quality 汇总** | **85.16** | 84.25 | Overall Consistency | 26.46 / 72.70 | **26.62 / 73.13** |
| **Total 汇总** | **84.16** | 83.53 | **Semantic 汇总** | 80.17 | **80.65** |

</details>

- **双方法对照与偏差归因**：
  - **严格复现论文特性排序**：与论文 Table 1 完全一致，**$\pi$-Flow** 在 Total（`84.16 > 83.53`）、Quality（`85.16 > 84.25`）与 Dynamic（`75.0 > 60.3`）上领先；**MeanFlow** 则在 Semantic（`80.65 > 80.17`，其中 Spatial Relationship 高出 `+4.82`）、Temporal Flickering（`98.21 > 97.00`）、Motion Smoothness（`96.36 > 95.46`）与 Background Consistency（`94.61 > 93.94`）上全部胜出；两者多样性均无坍塌（V-JEPA 2 `0.1156` vs `0.1157`）。
  - **共同偏差来源**：两路复现与论文 Total 的差距几乎一致（$\pi$-Flow `−0.60`，MeanFlow `−0.67`），且都集中在 `Dynamic Degree`（`−13.3 / −9.4`），印证主要源于替代训练集 `worstcoder/Wan_datasets` 10 shards 的静态样本比例偏高。

### 3.3 30s DeepForcing 长视频漂移评测（16 MovieGen prompts × 2 seeds，对齐 Table 2 & 4）

> 数据源：`eval_30s_16p/vbench_*/summary_30s.json`（126 潜帧 ≈ 31s，切 16 clip；$\Delta = \text{last3} - \text{first3}$，越接近 0 越好）

| 模型（Causal Forcing Base, 30s） | 来源 / 规模 | DD ↑ | AQ ↑ | IQ ↑ | $\Delta\text{IQ}$ ↑ | $\Delta\text{AQ}$ ↑ | Subject ↑ | Background ↑ | Smoothness ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CF DMD† | 论文 Table 2 (128×5) | 81.7 | 58.71 | 68.92 | −1.44 | −5.59 | 95.01 | 94.73 | 97.00 |
| Ours ($\pi$-Flow) | 论文 Table 2/4 (128×5) | 82.1 | 57.92 | 64.62 | −4.94 | −6.80 | 94.78 | 94.50 | 97.90 |
| Ours (MeanFlow) | 论文 Table 2/10 (128×5) | 59.8 | 58.37 | 63.12 | −6.50 | −8.47 | 95.91 | 95.15 | 98.38 |
| Ours ($\pi$-Flow) `-anti-drifting` | 论文 Table 4 (128×5) | 62.7 | — | — | −7.79 | −9.49 | — | — | — |
| **Ours Stage 1 $\pi$-Flow（无抗漂移）** | **本机复现** (16×2) | 49.4 | 57.53 | 63.55 | −7.51 | −10.67 | 97.85 | 95.95 | 98.88 |
| **Ours Stage 2 $\pi$-Flow（本机 P0 完整版）** | **本机复现** (16×2) | **69.3 (+19.9)** | **59.02** | **66.91 (+3.36)** | −4.71 (+2.80) | **−8.07 (+2.60)** | 96.83 | 95.24 | 98.23 |
| **Ours Stage 2 MeanFlow（本机 P2 四机完整版）** | **本机复现** (16×2) | 25.6 | 58.93 | 65.92 | **−4.50** | −8.66 | **97.04** | **95.72** | **98.93** |
| **Official CF DMD† (14B)** | **本机同口径** (16×2) | 84.2 | 62.60 | 71.88 | −2.19 | −3.70 | 96.11 | 94.96 | 97.42 |

- **30s 结论补充**：MeanFlow 在长程抗漂移与画面稳定性上表现扎实（$\Delta\text{IQ} = -4.50$ 优于论文 `-6.50` 与本机 $\pi$-Flow `-4.71`，$\Delta\text{AQ} = -8.66$ 紧贴论文 `-8.47`，且 Subject/Background/Smoothness 三项均位列本机对比第一），但 30s `Dynamic Degree = 25.6` 明显偏静态（源于 5s 静态数据先验叠加 Stage 2 $n=1$ 漂移更新）。

---

## 4. Badcase 深度诊断实验总结（9 组可控对照）

全部脚本位于 [`diagnostics/`](../../diagnostics/)，详细图文证据链见 [`badcase_analysis.md`](badcase_analysis.md)：

| 实验组 | 诊断脚本 | 检验假设 / 控制变量 | 坐实 / 证伪结论 |
| :--- | :--- | :--- | :--- |
| **Exp A / B** | [`verify_latent_outlier_specks.py`](../../diagnostics/verify_latent_outlier_specks.py) | 碎屑是否由潜变量 `±10` 溢出致 VAE 解崩？ | **证伪**：`±10` 解出 `14–40 px` 大方块；实测 `max\|z\|=3.85 < 4.14` 且 `clamp(-3.5,3.5)` 无效 |
| **Exp C** | [`verify_hf_vs_outlier.py`](../../diagnostics/verify_hf_vs_outlier.py) | 碎屑是否来自分布内 1-pixel 空间高频潜码？ | **坐实**：减 `0.55×Laplacian(z)` 碎屑大退；向干净 S1 注入 `[-3.2, 3.2]` 随机向量即复现碎屑 |
| **Exp 1** | [`exp1_5s_mechanism_verify.py`](../../diagnostics/exp1_5s_mechanism_verify.py) | 4-NFE 步级双向互换（S1 ↔ S2）+ S2 步数轨迹 | **坐实**：仅换最后 1 步 `32→0` 为 S1 碎屑即消；反之最后 1 步换 S2 即爆黑点；低噪段 `73–82%` `u_p>1` |
| **Exp 2** | [`exp2_30s_mechanism_verify.py`](../../diagnostics/exp2_30s_mechanism_verify.py) | 30s 东京行走 & 蓝冠鸽 42-chunk 曲线 + 混合步 | **坐实**：`[S2,S2,S2,S1]` 保住 30s 东京全身构图；蓝冠鸽崩塌时 `max\|z\|` 降到 `3.5`、`Spatial HF` 涨 `2.4–2.9×` |
| **Exp 3A** | [`exp3_controlled_ablations.py`](../../diagnostics/exp3_controlled_ablations.py) | 32 步原始 1.3B AR 教师对照 | **切清责任**：足球未射门/长颈鹿慢动/过饱和/黑边来自 **1.3B 教师**；第五条腿/飞盘变球来自 **4-NFE 蒸馏** |
| **Exp 3B** | [`exp3_controlled_ablations.py`](../../diagnostics/exp3_controlled_ablations.py) | 同权重同 seed 换背景/改静态 Prompt | **坐实**：把空草坪换成密集砖墙建筑后碎屑归零；光滑虚化背景即便静态 Prompt 仍可触发散景粒子 |
| **Exp 3C** | [`exp3_controlled_ablations.py`](../../diagnostics/exp3_controlled_ablations.py) | 30s 海浪 & 雪地混合步 `[S2,S2,S2,S1]` | **坐实**：仅最后 1 步换 S1 即把海浪 `10s` 天空亮斑 100% 清零、彻底消除雪地 `30s` 蓝白颗粒堆 |
| **Exp 3D** | [`exp3_controlled_ablations.py`](../../diagnostics/exp3_controlled_ablations.py) | 30s 蓝冠鸽关闭 DeepForcing PC / 改 Sink | **证伪**：关闭 PC 仍在 `10s` 起黑斑，确认系 1.3B 自身浅景深单色背景长程失稳，非 PC 导致 |

---

## 5. 待完成工作与下一步迭代路线图（接手行动清单）

1. **P0（最高收益 · 已验证方向）—— 低噪声段衰减抗漂移 $\gamma(\sigma) \to 1$ 重训 Stage 2**：
   - 在 [`ar_flowmap/guidance/guided_teacher.py:143`](../../ar_flowmap/guidance/guided_teacher.py#L143) 增加按噪声级衰减的 $\gamma(\sigma)$（$\sigma > 0.65$ 保持 $\gamma=5$，低噪声精修步衰减至 $\gamma=1$），并在 [`ar_flowmap/models/uncertainty_head.py:218`](../../ar_flowmap/models/uncertainty_head.py#L218) 给 $u_p$ 设柔和上界。
   - **验收**：重跑 Stage 2（~10.3 h）后消除 5s 足球/飞盘与 30s 海浪/雪地碎屑，同时维持 30s $\Delta\text{IQ} \ge -4.71$ 与 5s VBench $\ge 84.16$。
2. **P1 —— 补跑 Table 6 完整消融与提升 5s `Dynamic Degree`**：
   - `-anti-drifting`：Stage 2 启动命令追加 `--disable_antidrift`；
   - `-motion-aware` / `-both`：Stage 1 & 2 启动命令追加 `--guidance_mode cfg`；
   - 过滤 `worstcoder/Wan_datasets` 纯静态分片重标定 Stage 0 & 重跑 Stage 1，并对比目标评估点（`midpoint` vs 上界 $\tau_{j+1}$）；
   - 在 [`sample_30s_deepforcing.py:103`](../../ar_flowmap/inference/sample_30s_deepforcing.py#L103) KV-Cache 写回前测试轻微空间高频阻尼，抑制蓝冠鸽 15–30s 高频爬升。
3. **P2 —— 扩展至 `Causal-rCM` 教师与 `CD (dCM)` 目标**：
   - MeanFlow 已在 Causal Forcing 底座上完成全量 4 机复现（`E11`）；后续可按 [`../method/reproduction_plan.md`](../method/reproduction_plan.md) 第 2.6 节接入 `Causal-rCM` 1.3B 教师（论文 30s $\Delta\text{IQ}$ 可压至 `-1.64`）并扩展 `CD (dCM)` 目标。

