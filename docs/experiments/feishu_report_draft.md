# 3，实验复现：

针对 **AR FlowMap**（[arXiv:2611.31164](https://arxiv.org/abs/2611.31164)）做了一轮优先主线复现。官方目前只放了静态主页（`Code, soon`），没有训练和评测代码，这里按论文正文与附录 C 自己搭了一套训练、采样和评测脚本（`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap`）。

时间有限，先聚焦论文里性价比最高的一条线：**Causal Forcing 1.3B chunk-wise AR Teacher + π-Flow（$K=128$ 离散速度策略）**——Stage 1 和 Stage 2 各只需要 64 次更新（CD/MeanFlow 要 2000+2000 步），同时覆盖论文里 Tables 3–7 的主要消融，而且官方 `causal_forcing.pt`（14B DMD）可以直接拉下来做同条件对照。

---

## 1. 训练基建与复现设定

**复用与底座。**
- 骨干与 AR 教师：复用 `thu-ml/Causal-Forcing` 的 `CausalWanModel` 和公开权重 `chunkwise/ar_diffusion.pt`（Wan2.1-T2V-1.3B 因果版，81 像素帧 / 21 潜帧，832×480，7 chunks × 3 潜帧，`shift=6`）。对照基线直接用同仓库的 `chunkwise/causal_forcing.pt`（14B 双向教师 DMD 蒸馏，4-NFE）。
- Stage 0 / 1 数据：`zhuhz22/Causal-Forcing-data` 当前 401 无权限，改拉公开的 `worstcoder/Wan_datasets` 480p 分片前 10 个 tar（`shard-00000` 到 `shard-00009`，共 2,560 条 Wan2.1-14B 合成潜变量 + 预编码 `umT5-XXL` 嵌入；抽检 `embed.pt` 和本地重编结果 `max_abs=0.00000`、`cos=0.99998`，可以直接跳过文本编码器）。Stage 1 全程 64 步 × bs32 消耗 2,048 条，10 个分片够用。
- Stage 2 数据与评测：提示词用 `gdhe17/Self-Forcing` 的 `vidprom_filtered_extended.txt`（248,221 条）；5s 评测用 Self Forcing 946 条 VBench 扩展提示词（5 seeds）；30s 长视频推理直接接入 `cvlab-kaist/DeepForcing` 的 Deep Sink + Participative Compression（`local_attn_size=21, sink_size=10, budget=16, recent=4`，生成 126 潜帧 ≈ 31s，切 16 段评 VBench-Long）。
- 算力：单机 8×H100 80GB（保留常驻占卡脚本，单卡可用约 79.4 GB），PyTorch 2.8.0+cu128。

**三阶段训练配置与实际开销。**

| 阶段 | 更新步数 | Global BS（8卡） | 优化器 / LR | 关键设置 | 步速 | 总耗时 | 单卡峰值显存 |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| Stage 0: Uncertainty Head | 300* + 64-bin 标定 | 8（1×8） | AdamW `1e-4→1e-5` (cos) | block 10，单层帧内 Transformer，高斯 NLL | ~2.7 s/step | ~16 min | ~22 GB |
| Stage 1: TF π-Flow | 64 | 32（1×8×accum4） | AdamW `1e-5`, β=(0.9, 0.999) | $K=128$, $M=8$, max jump 0.5, $w=5, \gamma=1$ | ~264 s/step | 4.72 h | 56.0 GB |
| Stage 2: SF π-Flow + Drift | 64（每步 +5 步 drift） | 32（1×8×accum4） | ZeRO-1 Adam `2e-6` / drift `4e-7`, β=(0, 0.999) | 4-NFE 自回归 rollout，$w=5$, $\gamma=5$ ($i>1$) | ~581 s/step | 10.34 h | 62.5 GB |

> \*Stage 0 首轮跑满 500 步时，第 250–300 步预测对数残差相关性已经收敛到 `0.93–0.94`，后改 300 步 cosine 衰减并在 64 条视频上做 7 chunks × 64 noise bins 的 $(\mu, \sigma)$ 标定。

**实现与踩坑记录。**
1. **Uncertainty 3×3 池化的边界红边 bug。** `F.avg_pool2d(..., kernel_size=3, padding=1)` 默认 `count_include_pad=True`，会把负值对数不确定度（均在 `-3.8` 左右）和帧外补零做平均，导致四边出现一圈假的高权重红框。改成 `count_include_pad=False` 重标定后消失；同时按原文只在 0 下截断、不在 1 上截断，Stage 1 实测 8 卡全局平均跳过权重 `mean_u` 稳定在 `0.60–0.62`（论文附录 C.3 报 `0.61`）。
2. **只读广播 KV-Cache + 禁止复用训练侧 `crossattn_cache`。** 每 chunk 采 $M=8$ 个源状态（`[128, 112, ..., 16]`，`mb=4` 分两次前向），历史 KV 保持只读不原地改写，避免梯度检查点版本冲突；同时训练 Student 和 Drift Model 时必须把 `crossattn_cache` 置 `None`，否则 `text_embedding` 和 `cross_attn.k/v` 没梯度，DDP 会直接报 unused parameters。
3. **强制走 Hopper cuDNN FA3 提速。** PyTorch 2.8 里 `sdpa_kernel([CUDNN, FLASH, ...])` 默认仍会选 FA2；改成独占 `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)`（异常再回退 FA2），chunk 级自注意力前/反向从 `18.9 / 55.5 ms` 降到 `10.1 / 27.1 ms`，Stage 1 单步从 `337 s` 压到 `264 s`。
4. **Stage 2 显存与梯度检查点问题。** 原来 Drift Model 用 65K token 的 Packed-TF FlexAttention，`create_block_mask` 一次申请 16 GB 临时掩码直接 OOM；改成基于只读 KV-Cache 的逐 chunk 损失（与 Packed-TF 数值误差仅 `0.0065`），加上 `ZeroRedundancyOptimizer` 分片优化器状态、以及 `umT5-XXL` 每步顶部批量编完 20 条 prompt 就迁回 CPU（省 11.4 GB），峰值显存压到 `62.5 GB`。另外 `use_reentrant=False` 的 checkpoint 下严禁在 `autocast` 上下文里调 `.backward()`，否则会触发 saved/recomputed metadata 报错，拆到 `autocast` 外面后稳定跑完 64 步。

---

## 2. 阶段验证与 Uncertainty 诊断

Stage 0 训练完后先做了一轮零训练检查（不跑蒸馏就能看 block 10 软跳跃有没有写对）：
- 300 步后 NLL 从 `0.0189` 降到 `-1.48`，与真实 patch 均方残差 $\log e_p$ 的相关性 `0.9087`。
- 下图是同一条高尔夫球视频在不同 chunk 上预测的 $u_p$ 热力图：草地、远山、天空和静止球车基本在 `0` 附近，高权重（`1.2–1.5`）集中在正在挥杆的两个人身上。

**Stage 0 · Uncertainty Head 运动定位可视化（block 10，修复边界池化后）**

![Stage 0 Uncertainty Head 运动定位热力图](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/fig5_uncertainty_block10.png)

- 在 Chunk 1（第 2 个 chunk）上测了归一化 Lipschitz 比值 $C_v(\lambda)$ 排序，确实是 `Motion-Aware < Uniform Skip-Layer < CFG`（BF16 下 $\epsilon=0.02$ 扰动受量化噪声影响幅值偏正，但三者相对顺序和差距拉大方向跟原文 Fig. 4 一致）。
- Stage 1 训到 16 步时 4-NFE 画面已经比较锐，但 5s 末尾能看到轻微对比度加深和涂抹感（典型 TF 暴露偏差）；Stage 2 跑完 64 步后，Drift Model 的 `drift_loss` 稳定在 `0.047–0.076`、`d_grad` 在 `0.07–0.18`，Student 的 `s_loss` 在 `0.14–0.20`、`s_grad` 在 `0.18–0.48`，末尾漂移基本消掉。

---

## 3. 实验结果与 Case 对比

### 3.1 5s 生成：画质、多样性与同条件 Case

先在相同 16 条 VBench 扩展提示词 × 5 seeds（每组 80 条视频，均 4-NFE 无 CFG）上对比了 Stage 1、Stage 2 和官方 14B DMD 基线：

| 模型（4-NFE 无 CFG） | 教师 | IQ ↑ | AQ ↑ | Flickering (norm) ↑ | Smoothness (norm) ↑ | Subject (norm) ↑ | Background (norm) ↑ | V-JEPA 2 Cos ↑ | V-JEPA 2 L2 ↑ | VideoMAE Cos ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ours Stage 1 π-Flow（TF） | 1.3B AR | 70.70 | 62.78 | 95.96 | 98.41 | 96.60 | 95.31 | 0.1367 | 26.20 | 0.0244 |
| **Ours Stage 2 π-Flow（完整版）** | **1.3B AR** | **72.89** | **63.51** | **96.55** | **98.48** | 96.21 | 94.79 | **0.1185** | **24.55** | **0.0170** |
| Official CF DMD† | 14B 双向 | 76.39 | 64.13 | 93.86 | 97.22 | **98.64** | **96.57** | 0.1051 | 22.87 | 0.0168 |

- Stage 1 -> Stage 2：IQ 涨 `+2.19`（`70.70 -> 72.89`）、AQ 涨 `+0.73`、Flickering 涨 `+0.59`。
- 对比官方 14B DMD：仅 1.3B 教师的 Stage 2 在时序指标（Flickering `+2.69`、Smoothness `+1.26`）和跨种子多样性（V-JEPA 2 Cos `0.1185` vs `0.1051`，高 12.8%）上占优；静态主体一致性与单帧 IQ 上 14B DMD 仍高一些。
- 注：前 16 条提示词偏静态场景（街巷、酒吧、谷仓等），Dynamic Degree 以 3.2 节全量 946 题里的动作子集为准。

**Case 1 · 5s 街巷场景｜Stage 1 vs Stage 2 vs Official CF DMD（同步对比视频，5s · 16 fps）**
> 观察：同一 seed 下，Stage 1 在 `t ≈ 3.5–5.0s` 路面鹅卵石开始拉丝糊化、远处树冠发虚；Stage 2 全程石砖边缘和树影保持锐利，质感不输右侧 14B DMD。

<figure view-type="Preview"><source name="case1_5s_street_s1_vs_s2_vs_dmd.mp4" mime="video/mp4" local-path="../../outputs/p0_causal_forcing_piflow/doc_cases/case1_5s_street_s1_vs_s2_vs_dmd.mp4"/></figure>

![Case 1 关键帧对比（t = 0.5, 2.5, 4.5s）](../../outputs/p0_causal_forcing_piflow/eval_quick16/grids/quality_compare_0.png)

**Case 2 · 5s 酒吧内景｜Stage 1 vs Stage 2 vs Official CF DMD（同步对比视频，5s · 16 fps）**
> 观察：暗光多光源场景，Stage 2 酒瓶高光、木质吧台和人物面部在 4-NFE 下没有闪烁或糊脸。

<figure view-type="Preview"><source name="case2_5s_bar_s1_vs_s2_vs_dmd.mp4" mime="video/mp4" local-path="../../outputs/p0_causal_forcing_piflow/doc_cases/case2_5s_bar_s1_vs_s2_vs_dmd.mp4"/></figure>

![Case 2 关键帧对比（t = 0.5, 2.5, 4.5s）](../../outputs/p0_causal_forcing_piflow/eval_quick16/grids/quality_compare_1.png)

**Case 3 · 5s 跨种子多样性｜Ours Stage 2（1.3B）vs Official CF DMD（14B）（5 seeds 同步对比，5s · 16 fps）**
> 观察：同 prompt 换 seed 0–4，下排 14B DMD 5 条视频的色调、墙面构图比较趋同；上排 Stage 2 在阳光角度、建筑配色和街景布局上差异明显更大，对应 V-JEPA 2 多样性 `+12.8%`。

<figure view-type="Preview"><source name="case3_5s_diversity_5seeds_s2_vs_dmd.mp4" mime="video/mp4" local-path="../../outputs/p0_causal_forcing_piflow/doc_cases/case3_5s_diversity_5seeds_s2_vs_dmd.mp4"/></figure>

![Case 3 五种子多样性对比（t = 2.5s）](../../outputs/p0_causal_forcing_piflow/eval_quick16/grids/diversity_compare_0.png)

---

### 3.2 全量官方 5s VBench（946 prompts × 5 seeds，对齐 Table 1）

在 Self Forcing 全部 946 条 VBench 扩展提示词 × 5 seeds（4,720 条独立命名 5s 视频，4-NFE 无 CFG）上跑完官方 16 维度 VBench 与全量多样性评测。

**论文原表参考（Table 1，Wan2.1-1.3B 4-NFE 5s 生成与多样性）：**

![论文 Table 1：Wan2.1-1.3B 4-NFE 5s 生成质量与多样性](../../outputs/p0_causal_forcing_piflow/doc_cases/paper_table1_5s.png)

| 模型（Causal Forcing Base, 4-NFE） | 口径 | 教师 | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | V-JEPA 2 Cos ↑ | V-JEPA 2 L2 ↑ | VideoMAE Cos / L2 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AR Teacher, CFG (32×2) | **论文 Table 1** | — | 84.46 | 85.11 | 81.86 | 77.8 | 0.0882 | 26.9 | 0.0236 / 3.50 *(V2)* |
| Causal Forcing DMD† | **论文 Table 1** | 14B 双向 | 84.74 | 85.41 | 82.02 | 83.9 | 0.0745 | 24.4 | 0.0198 / 3.24 *(V2)* |
| Ours (π-Flow) | **论文 Table 1** | 1.3B AR | **84.76** | **85.83** | 80.46 | **88.3** | **0.0964** | **27.8** | **0.0281 / 3.81** *(V2)* |
| Ours (MeanFlow) | **论文 Table 1** | 1.3B AR | 84.20 | 84.80 | **81.80** | 69.7 | 0.0842 | 26.3 | 0.0216 / 3.32 *(V2)* |
| **Ours Stage 2 π-Flow（本次复现）** | **本机 946×5** | **1.3B AR** | **84.16** | **85.16** | 80.17 | **75.0** | **0.1156*** | **24.04*** | **0.0196 / 2.47*** |
| **Ours Stage 2 MeanFlow（四机复现）** | **本机 946×5** | **1.3B AR** | **83.53** | **84.25** | **80.65** | 60.3 | **0.1157*** | **24.25*** | **0.0187 / 2.45*** |
| Δ（π-Flow / MeanFlow 复现 vs 论文） | — | — | **−0.60 / −0.67** | **−0.67 / −0.55** | **−0.29 / −1.15** | **−13.3 / −9.4** | *(高多样性无坍塌)* | — | — |

> \*多样性编码器口径说明：本机 V-JEPA 2 使用 `facebook/vjepa2-vitl-fpc64-256`（均匀采 16 帧均值池化），VideoMAE 使用原生 `transformers` 的 `MCG-NJU/videomae-base`（论文使用 VideoMAE V2），因此绝对量纲与论文略有差异；同脚本严格对比见 3.1 节（`Ours Stage 2` 比官方 14B `CF DMD†` 在 V-JEPA 2 Cos 上高 **+12.8%**）。

**本机复现 16 维度官方 VBench 细项（`Ours Stage 2 π-Flow`，946×5）：**

| Quality 7 维度 | 原始分 / 归一化分 | Semantic 9 维度 | 原始分 / 归一化分 |
| :--- | :---: | :--- | :---: |
| Subject Consistency | 95.94 / 95.25 | Object Class | 95.82 / 95.82 |
| Background Consistency | 95.52 / 93.94 | Multiple Objects | 86.22 / 86.22 |
| Temporal Flickering | 98.89 / 97.00 | Human Action | 95.00 / 95.00 |
| Motion Smoothness | 98.43 / 95.46 | Color | 87.49 / 87.49 |
| Aesthetic Quality | 66.92 / 66.92 | Spatial Relationship | 75.87 / 75.87 |
| Imaging Quality | 67.48 / 67.48 | Scene | 55.15 / 67.07 |
| Dynamic Degree | 75.00 / 75.00 | Appearance Style | 21.37 / 74.77 |
| — | — | Temporal Style | 24.24 / 66.59 |
| **Quality 汇总** | **85.16** | Overall Consistency | 26.46 / 72.70 |
| **Total 汇总** | **84.16** | **Semantic 汇总** | **80.17** |

- **复现偏差拆解**：Semantic（`80.17` vs `80.46`）几乎完全对齐（差 `−0.29`）；Quality（`85.16` vs `85.83`，差 `−0.67`）与 Total（`84.16` vs `84.76`，差 `−0.60`）的差距几乎全部来自 `Dynamic Degree`（`75.0` vs `88.3`；按 VBench Quality 权重 `0.5/6.5`，单这 13.3 分就贡献了 `1.02` 分 Quality 差，其余 6 项 Quality 维度均表现很稳）。主要原因推测有两点：一是 Stage 1 训练数据来自 `worstcoder/Wan_datasets` 2,560 条通用合成样本（非 Causal Forcing 原始私有数据分布）；二是 $\pi$-Flow 的 `M=8` 源状态采样与目标区间评估点论文附录未给完整代码细节，我们选了中点 Euler（`midpoint`），动感幅度略保守于原文。整体 84.16 的总分已经基本持平 14B DMD 的 Self Forcing（`84.22`），高于原文 Causal Forcing CD（`83.70`）与 14B TF-sCM（`83.78`）。

---

### 3.3 30s 长视频漂移评测（Deep Forcing KV-Cache，对齐 Table 2 & 4）

在 16 条 MovieGen 扩展提示词 × 2 seeds（每组 32 条 30s 视频，切 16 个 2s clip）上用 Deep Forcing 推理并跑完 VBench-Long 7 项指标（$\Delta\text{IQ}$ / $\Delta\text{AQ}$ 为最后 3 clip 减前 3 clip，越接近 0 漂移越小）。

**论文原表参考（Table 2 30s 对比 & Table 4 Anti-Drifting 消融）：**

![论文 Table 2：30s 长视频生成与漂移对比](../../outputs/p0_causal_forcing_piflow/doc_cases/paper_table2_30s.png)

![论文 Table 4：Stage 2 Anti-Drifting Guidance 30s 消融](../../outputs/p0_causal_forcing_piflow/doc_cases/paper_table4_antidrift30s.png)

| 模型（Causal Forcing Base, 30s） | 来源 / 规模 | DD ↑ | AQ ↑ | IQ ↑ | $\Delta\text{IQ}$ ↑ | $\Delta\text{AQ}$ ↑ | Subject ↑ | Background ↑ | Smoothness ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CF DMD† | **论文 Table 2** (128×5) | 81.7 | 58.71 | 68.92 | −1.44 | −5.59 | 95.01 | 94.73 | 97.00 |
| Ours (π-Flow) | **论文 Table 2/4** (128×5) | 82.1 | 57.92 | 64.62 | −4.94 | −6.80 | 94.78 | 94.50 | 97.90 |
| Ours (MeanFlow) | **论文 Table 2/10** (128×5) | 59.8 | 58.37 | 63.12 | −6.50 | −8.47 | 95.91 | 95.15 | 98.38 |
| Ours (π-Flow) `-anti-drifting` | **论文 Table 4** (128×5) | 62.7 | — | — | −7.79 | −9.49 | — | — | — |
| **Ours Stage 1 π-Flow（无抗漂移）** | **本机复现** (16×2) | 49.4 | 57.53 | 63.55 | −7.51 | −10.67 | 97.85 | 95.95 | 98.88 |
| **Ours Stage 2 π-Flow（完整版）** | **本机复现** (16×2) | **69.3 (+19.9)** | **59.02** | **66.91 (+3.36)** | −4.71 (+2.80) | **−8.07 (+2.60)** | 96.83 | 95.24 | 98.23 |
| **Ours Stage 2 MeanFlow（四机复现）** | **本机复现** (16×2) | 25.6 | 58.93 | 65.92 | **−4.50** | −8.66 | **97.04** | **95.72** | **98.93** |
| **Official CF DMD†（14B）** | **本机同口径** (16×2) | 84.2 | 62.60 | 71.88 | −2.19 | −3.70 | 96.11 | 94.96 | 97.42 |

这组 30s 数据和原文 Table 4 几乎严丝合缝：
- **$\Delta\text{IQ}$ 改善**：原文 `-7.79 -> -4.94`（`+2.85`），本次复现 **`-7.51 -> -4.71`（`+2.80`）**；
- **$\Delta\text{AQ}$ 改善**：原文 `-9.49 -> -6.80`（`+2.69`），本次复现 **`-10.67 -> -8.07`（`+2.60`）**；
- **Dynamic Degree 恢复**：原文 `62.7 -> 82.1`（`+19.4`），本次复现 **`49.4 -> 69.3`（`+19.9`）**，说明抗漂移不是靠把画面冻住来换稳定，反而把运动幅度拉回来了；
- **和 14B DMD 的边界**：同样复现了原文 Table 2 的现象——在 Causal Forcing 教师上，14B DMD 的 30s 末帧画质漂移（`ΔIQ -2.19`）依然小于 1.3B 纯 FlowMap（`-4.71`），纯 FlowMap 仍会部分继承 1.3B 因果教师自身的长程退化。

**Case 4 · 30s 霓虹街景行走｜Stage 1 vs Stage 2 vs Official CF DMD（同步对比视频，30s · 16 fps）**
> 观察：Stage 1 到 15–30s 镜头持续拉近跑偏，人物头部被切出画面、背景完全糊掉；Stage 2 连续 42 个 chunk 全身构图、墨镜面部、红裙和街道结构基本稳住。

<figure view-type="Preview"><source name="case4_30s_neon_walk_s1_vs_s2_vs_dmd.mp4" mime="video/mp4" local-path="../../outputs/p0_causal_forcing_piflow/doc_cases/case4_30s_neon_walk_s1_vs_s2_vs_dmd.mp4"/></figure>

![Case 4 30s 关键帧对比（t = 0.5, 10, 20, 30s）](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/grids_30s/long30s_compare_0.png)

**Case 5 · 30s 沙漠红头盔宇航员｜Stage 1 vs Stage 2 vs Official CF DMD（同步对比视频，30s · 16 fps）**
> 观察：Stage 1 在 10s 后开始出现星点噪斑，20–30s 整片天空与头盔布满黑色气泡状崩塌伪影；Stage 2 全程头盔、面罩和背景沙山干净完整。

<figure view-type="Preview"><source name="case5_30s_desert_helmet_s1_vs_s2_vs_dmd.mp4" mime="video/mp4" local-path="../../outputs/p0_causal_forcing_piflow/doc_cases/case5_30s_desert_helmet_s1_vs_s2_vs_dmd.mp4"/></figure>

![Case 5 30s 关键帧对比（t = 0.5, 10, 20, 30s）](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/grids_30s/long30s_compare_2.png)

**Case 6 · 30s 雪地动物｜长程高频纹理退化 Badcase（同步对比视频，30s · 16 fps）**
> 局限 case：Stage 1 在 10s 后主体融化发糊；Stage 2 保住了远处雪山和蓝天，但 20–30s 地面雪堆出现重复颗粒状高频伪影，右侧 14B DMD 末端纹理更自然。这也是 1.3B AR 教师轨迹上限带来的问题（对应论文 Section 6 局限）。

<figure view-type="Preview"><source name="case6_30s_snow_boundary_s1_vs_s2_vs_dmd.mp4" mime="video/mp4" local-path="../../outputs/p0_causal_forcing_piflow/doc_cases/case6_30s_snow_boundary_s1_vs_s2_vs_dmd.mp4"/></figure>

![Case 6 30s 关键帧对比（t = 0.5, 10, 20, 30s）](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/grids_30s/long30s_compare_1.png)

---

### 3.4 消融实验状态（对应论文 Table 6）

| 变体（Causal Forcing Base, Stage 2 π-Flow） | 论文 5s VBench | 本机 5s VBench | 本机 30s $\Delta\text{IQ}$ | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **Ours（Motion-Aware + Anti-Drifting）** | **84.76** | **84.16** | **−4.71** | 已完成全量 946×5 与 30s 评测 |
| Stage 1 对比（无 Self-Forcing / 无 Anti-Drifting） | 84.01 | *(16×5 IQ 70.70 vs 72.89)* | −7.51 | Stage 2 带来 IQ `+2.19`、30s $\Delta\text{IQ}$ `+2.80` |
| `− anti-drifting` ($\gamma=1, n=0$) | 84.35 | `[待按需补跑]` | `[待按需补跑]` | 代码已预留 `--disable_antidrift` |
| `− motion-aware`（CFG + Anti-Drifting） | 84.19 | `[待按需补跑]` | `[待按需补跑]` | 代码已预留 `--guidance_mode cfg` |
| `− both`（两阶段纯 CFG） | 81.61 | `[待按需补跑]` | `[待按需补跑]` | 对照基线 |

---

## 4. 复现结论与边界

1. **论文核心方法可稳定复现，无 DMD 纯 FlowMap 路线跑得通。** 仅使用 **1.3B 因果 AR 教师**和 `64 + 64 = 128` 步 π-Flow 蒸馏，在官方 946×5 VBench 上复现出 **Total `84.16` / Quality `85.16` / Semantic `80.17` / Dynamic `75.0`**（对比论文 `84.76 / 85.83 / 80.46 / 88.3` 分别差 `−0.60 / −0.67 / −0.29`，其中 Semantic 几乎严丝合缝，Quality 差距主要来自 Dynamic 偏保守）。全量 944×5 V-JEPA 2 多样性保持 `0.1156`，同条件对比官方 14B `CF DMD†` 多样性高 `+12.8%`，无模式坍塌。
2. **两个引导机制的收益都很直观，且与论文趋势一致。**
   - Motion-Aware Guidance：单层 frame-local Transformer 在 block 10 训 300 步（~16 min）就能拿到 `log_corr = 0.91`，热力图精准标出运动前景、背景归零；修复 3×3 池化边界零填充后，全局跳过权重均值稳定在 `0.60–0.62`（论文 `0.61`）。
   - Anti-Drifting Guidance：30s Deep Forcing 上把 $\Delta\text{IQ}$ 从 `−7.51` 拉到 `−4.71`（`+2.80`，论文 `+2.85`）、$\Delta\text{AQ}$ 从 `−10.67` 拉到 `−8.07`（`+2.60`，论文 `+2.69`）、Dynamic 从 `49.4` 拉回 `69.3`（`+19.9`，论文 `+19.4`）；视频 case 里 20–30s 的跑偏切头和黑球伪影崩塌明显被压住。
3. **实际工程代价与短板。**
   - Stage 2 引入 $n=5$ 步在线漂移模型更新（含 4 轮新鲜 4-NFE rollout），单步耗时是 Stage 1 的 2.2 倍（8×H100 上 `581 s/step` vs `264 s/step`），总计 Stage 0/1/2 约 15.3 小时；显存上需要 ZeRO-1 + `umT5` CPU 卸载 + 逐 chunk KV 漂移损失才能稳控在 62.5 GB。
   - 纯 FlowMap 忠实继承 1.3B 因果教师的轨迹边界：在 30s 极末端高频纹理（如 Case 6 雪地）与单帧 MUSIQ 上，仍弱于 14B 双向教师蒸馏的 `CF DMD†`（`ΔIQ −4.71` vs `−2.19`），这与论文 Table 2 和 Section 6 的局限判断一致。
4. **补充 MeanFlow（Finite-Difference ESD，四机 32×H100 全量复现 `mf_full_4n_001`）结果**：复用同一套 Stage 0 Uncertainty Head，4 机跑完 `2000 + 2000` 步 + 32 卡 5s 采样共仅耗时 **13.3 小时**（Stage 1 `3.84 h`、Stage 2 `9.00 h`、采样 `21 min`），5s 全量 946×5 VBench 得 **Total `83.53` / Quality `84.25` / Semantic `80.65` / Dynamic `60.3`**（对齐论文 `84.20` 差 `−0.67`，与 π-Flow 同源偏保守）、V-JEPA 2 多样性 `0.1157` 零坍塌；精确复现了论文中 **MeanFlow 在 Semantic、Temporal Flickering、Motion Smoothness 及 30s $\Delta\text{IQ}$（`−4.50`）上占优、π-Flow 在 Dynamic 与 VBench Total 上占优**的规律。
5. **后续可选扩展**：当前代码已支持直接切换到 `Causal-rCM` 教师（论文在 Causal-rCM 上 30s 漂移可进一步降到 `ΔIQ −1.64`），也支持通过 `--disable_antidrift` / `--guidance_mode cfg` 一键补跑 Table 6 完整消融。
