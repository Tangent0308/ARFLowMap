# AR Video FlowMap 复现 Badcase 深度分析与实验验证报告

> **对应复现项目**：`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap`（Fast-Track P0：Causal Forcing 1.3B Chunk-wise AR Teacher + $\pi$-Flow $K=128$）  
> **对应配置文件**：[`configs/p0_causal_forcing_piflow.yaml`](../../configs/p0_causal_forcing_piflow.yaml)  
> **文档结构**：**先给经实验坐实的核心结论 → 再逐条展开对应证据与中文图注 → 再给可直接落地的优化抓手 → 最后附上排查中被实验证伪的直觉假设**（避免后续走弯路）。

---

## 一、核心结论总览（先看结论）

在 5s（VBench 946×5）与 30s（MovieGen + DeepForcing）评测集 Badcase 上跑完 **9 组可控对照实验**（脚本：[`verify_latent_outlier_specks.py`](../../diagnostics/verify_latent_outlier_specks.py)、[`verify_hf_vs_outlier.py`](../../diagnostics/verify_hf_vs_outlier.py)、[`exp1_5s_mechanism_verify.py`](../../diagnostics/exp1_5s_mechanism_verify.py)、[`exp2_30s_mechanism_verify.py`](../../diagnostics/exp2_30s_mechanism_verify.py)、[`exp3_controlled_ablations.py`](../../diagnostics/exp3_controlled_ablations.py)）后，得到以下 **4 条已坐实的核心结论**与 **1 条零重训即可生效的工程发现**：

1. **结论一（碎屑/颗粒的真正成因）**：5s 足球/飞盘草坪与天空的悬浮碎屑、30s 海浪天空亮斑、30s 雪地蓝白颗粒堆，**不是潜变量数值溢出把 VAE 解崩了**，而是 **Stage 2 在最后 1–2 步低噪声精修段（`64→32→0`）**由过强的高频反静滞引导（`w=5, γ=5` 且低噪段 `73–82%` patch 的 `u_p > 1.0`）在完全正常的 `[-3.85, +3.85]` 潜空间内主动“画”出来的分布内微粒。
2. **结论二（为什么只有特定场景中招）**：画面结构决定了这股高频推力“有没有正常出口”——**密集刚性结构（砖墙、建筑、霓虹街）或真实水花纹理能自然吸收高频能量**，而**大片低频平滑空背景（草坪、纯蓝天、浅景深纯色虚化背景）**缺乏边缘可锐化，极易被推向悬浮微粒/散景斑点。
3. **结论三（教师上限 vs 蒸馏误差的责任切割）**：经 32 步原始 AR 教师（`ar_diffusion.pt`）对照证实——**足球没踢门、长颈鹿慢动偏静态、过饱和卡通色调和底部黑边水印，100% 继承自 1.3B 教师本身**；而**长颈鹿 `t=4.5s` 长出第五条腿、飞盘变成沙滩球**，则是 **4-NFE 因果大跨步蒸馏**引入的误差。
4. **结论四（30s 蓝冠鸽黑球属另一类长程失稳）**：Case 7 蓝冠鸽并非 Stage 2 从零制造，也不是 DeepForcing KV 压缩所致——**无抗漂移的 Stage 1 在 `t=10s` 就已满屏黑斑**，根因是 1.3B 模型自身在浅景深单色背景上的长程空间高频失稳（`Spatial HF` 单调飙升 `2.4–2.9×`，而 `max|z|` 反而降到 `3.5`），Stage 2 实际是将爆发从 `10s` 推迟到了 `20s`。
5. **立即可用的工程验证方案**：无需重训，仅推理时采用 **`[S2, S2, S2, S1]`（前 3 步高噪声用 Stage 2 稳构图抗漂移，最后 1 步低噪声 `32→0` 用 Stage 1 收尾细节）**，就能同时大幅/彻底消除 5s 足球、5s 飞盘、30s 海浪、30s 雪地的低噪声颗粒伪影，同时在 30s 东京行走上完整保留 Stage 2 的防漂移全身构图。对应下一轮重训的 **P0 改动**即：**在 Stage 2 中按噪声级于低噪声段衰减 $\gamma(\sigma) \to 1$**。

### 涉及的典型 Badcase 索引表（全部来自标准评测集，同 seed 三模型对照）

| 编号 | 评测集来源 | 场景与量化信号 | 肉眼核心问题 | 本地视频 / 关键帧图 |
| :--- | :--- | :--- | :--- | :--- |
| **Case 3c** | 5s VBench #175 | 足球射门（`A person is shooting goal (soccer)`，seed 0，`Human Action = False`） | 未落实射门/扑救；`t=4.5s` Stage 2 比 Stage 1 多出大片褐黑色碎屑 | [`case_5s_bad_soccer_s1_vs_s2_vs_dmd.mp4`](../../outputs/p0_causal_forcing_piflow/doc_cases/case_5s_bad_soccer_s1_vs_s2_vs_dmd.mp4) / [`grid_5s_bad_soccer.png`](../../outputs/p0_causal_forcing_piflow/eval_extra_5s/grids/grid_5s_bad_soccer.png) |
| **对照样本** | 5s VBench #187 | 扔接飞盘（`A person is catching or throwing frisbee`，seed 0，`Human Action = False`） | 飞盘画成沙滩球；`t=4.5s` Stage 2 天空草坪爆黑点（Stage 1 干净）；底部黑边 | [`case_5s_bad_frisbee_s1_vs_s2_vs_dmd.mp4`](../../outputs/p0_causal_forcing_piflow/doc_cases/case_5s_bad_frisbee_s1_vs_s2_vs_dmd.mp4) / [`grid_5s_bad_frisbee.png`](../../outputs/p0_causal_forcing_piflow/eval_extra_5s/grids/grid_5s_bad_frisbee.png) |
| **Case 3d** | 5s VBench #326 | 长颈鹿饮水（`a giraffe bending down to drink water from a river`，seed 0，`Dynamic Degree = 0`） | 5 种子全未过动态阈值；`t=4.5s` 长出第五条腿；色调过饱和偏动画感 | [`case_5s_bad_giraffe_s1_vs_s2_vs_dmd.mp4`](../../outputs/p0_causal_forcing_piflow/doc_cases/case_5s_bad_giraffe_s1_vs_s2_vs_dmd.mp4) / [`grid_5s_bad_giraffe.png`](../../outputs/p0_causal_forcing_piflow/eval_extra_5s/grids/grid_5s_bad_giraffe.png) |
| **Case 6** | 30s MovieGen #1 | 雪地猛犸象（seed 0） | Stage 2 救回 Stage 1 主体融化，但 `20–30s` 地面雪堆颗粒化成蓝白鹅卵石堆 | [`case6_30s_snow_boundary_s1_vs_s2_vs_dmd.mp4`](../../outputs/p0_causal_forcing_piflow/doc_cases/case6_30s_snow_boundary_s1_vs_s2_vs_dmd.mp4) / [`long30s_compare_1.png`](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/grids_30s/long30s_compare_1.png) |
| **Case 7** | 30s MovieGen #6 | 蓝冠鸽特写（seed 0，Stage 2 单视频 `ΔIQ = −18.14` vs 14B DMD `+2.20`） | Stage 1 在 10s 起黑斑，Stage 2 延后到 20–30s 仍被大块黑色粒子淹没 | [`case7_30s_pigeon_badcase_s1_vs_s2_vs_dmd.mp4`](../../outputs/p0_causal_forcing_piflow/doc_cases/case7_30s_pigeon_badcase_s1_vs_s2_vs_dmd.mp4) / [`long30s_badcase_pigeon.png`](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/grids_30s/long30s_badcase_pigeon.png) |

---

## 二、分结论与对应实验证据

---

### 2.1 结论一：5s/30s 悬浮碎屑与颗粒过锐化，由 Stage 2 低噪声精修步的分布内高频引导直接造成

**为什么会这样（机制链）**：
- 在 Linear Flow Matching 中 $v = (x_t - x_0)/t$，因此 Stage 2 的 Anti-Drifting 引导 $+4(v_\phi - v_\psi)$（[`guided_teacher.py:139`](../../ar_flowmap/guidance/guided_teacher.py#L139)）等价于把预测干净画面推向：
  $$\hat{x}_0^{\star} = \hat{x}_0^{\text{teacher}} + 4\big(\hat{x}_0^{\text{teacher}} - \hat{x}_0^{\text{drift}}\big)$$
- 自回归学生滚动漂移的主要表现就是**越往后越平滑、越静止**（如足球 Stage 1 帧间变化 `temp_diff` 从第 0 块的 `0.24` 跌到第 6 块的 `0.038`）。在线 Drift Model $v_\psi$（[`stage2_piflow.py:446`](../../ar_flowmap/trainers/stage2_piflow.py#L446)）学到这种静滞趋势后，$+4(v_\phi - v_\psi)$ 就会拼命向**“更高空间对比度 + 更剧烈帧间变化”**推送。
- 同时，实测低噪声段（`sigma = 0.30`，对应最后 1 步 `32→0`）的 Stage 0 跳过权重 `skip_u`：足球有 **`82.4%`**、飞盘有 **`73.4%`** 的 patch 超过 `1.0`（均值 `1.14–1.16`），使 Motion-Aware 与 Anti-Drifting 在低噪声细节阶段全图满功率叠加。
- Wan2.1 3D VAE 每个 `8×8` 潜像素有 16 个通道自由度，在正常 `[-3, +3]` 内本来就能合法编码细小微粒（草屑、灰尘、水沫、散景斑），于是这股低噪声高频推力直接把空背景推进了“微粒潜码”子流形。

#### 证据 1A：原片反常现象（没开抗漂移的 Stage 1 干净，开了抗漂移的 Stage 2 反而爆碎屑）

**【图 1 · 5s 评测集原片对比（Case 3c 足球射门）】**
- **实验 Setting**：VBench 评测集 #175（`A person is shooting goal (soccer)`），`seed=0`，均 **4-NFE 无 CFG** 推理；
- **行含义（从上到下）**：第 1 行 = **Ours Stage 2（1.3B AR，SF + 抗漂移 `γ=5`）**；第 2 行 = **Ours Stage 1（1.3B AR，纯 TF，无抗漂移 `γ=1`）**；第 3 行 = **Official CF DMD（14B 双向大教师 DMD）**；
- **列含义（从左到右）**：`t = 0.5s`、`t = 2.5s`、`t = 4.5s`；
- **看点**：对比第 1 行与第 2 行最右侧 `t = 4.5s`——Stage 1 草地干净，反而是 Stage 2 爆出大片褐黑色碎屑。

![图 1：Case 3c 足球射门原片对比](../../outputs/p0_causal_forcing_piflow/eval_extra_5s/grids/grid_5s_bad_soccer.png)

#### 证据 1B：4-NFE 步级双向因果互换（最硬核证据，精准锁定低噪声精修步）

**【图 2 · 实验 1（4-NFE 步级双向因果互换，5s 足球与飞盘 `t=4.5s`）】**
- **实验 Setting**：固定 `seed=0`，仅展示 `t = 4.5s`（Chunk 6）。每 chunk 固定 4 步去噪（步 1: `128→96`、步 2: `96→64`、步 3: `64→32`、步 4: `32→0`），通过在不同步数切换使用 `Stage 1 (S1)` 与 `Stage 2 (S2)` 权重做 6 路对照（两模型各自维护同步干净 KV-Cache）；
- **行含义（从上到下）**：第 1 行 = **Case 3c 足球射门**；第 2 行 = **对照样本：公园扔接飞盘**；
- **列含义（从左到右，括号为 4 步所用模型 `[步1, 步2, 步3, 步4]`）**：
  1. **第 1 列**：纯 Stage 1 `[S1, S1, S1, S1]`（全程干净）；
  2. **第 2 列**：纯 Stage 2 `[S2, S2, S2, S2]`（满屏碎屑）；
  3. **第 3 列**：前 3 步高噪声用 S2 + **仅最后 1 步低噪声 `32→0` 换 S1** `[S2, S2, S2, S1]`；
  4. **第 4 列**：前 2 步高噪声用 S2 + **后 2 步 `64→32→0` 换 S1** `[S2, S2, S1, S1]`；
  5. **第 5 列**：前 2 步用干净 S1 + **后 2 步换 S2** `[S1, S1, S2, S2]`；
  6. **第 6 列**：前 3 步全用干净 S1 + **仅最后 1 步低噪声 `32→0` 换 S2** `[S1, S1, S1, S2]`；
- **看点**：第 3–4 列把低噪声步换成 S1 后，**足球与飞盘碎屑几乎/100% 消失**；反之第 6 列仅把最后 1 步换成 S2，**原本干净的 S1 瞬间炸满黑点**（草坪高频能量 `bot_HF` 从 `0.096` 跳到 `0.132`）。

![图 2：实验 1 4-NFE 步级因果互换](../../diagnostics/exp1_step_swap_soccer_frisbee.png)

#### 证据 1C：Stage 2 纵向训练轨迹（碎屑随 Stage 2 更新单调增长）

**【图 3 · 实验 1（Stage 2 训练步数轨迹，Case 3c 足球 `t=4.5s`）】**
- **实验 Setting**：固定足球射门、`seed=0`、4-NFE 无 CFG，截取 `t = 4.5s`，依次加载 Stage 2 每 16 步保存的 checkpoint；
- **列含义（从左到右）**：`Step 0（起训点 Stage 1，late_td=0.039）` → `Step 16（0.059）` → `Step 32（0.081）` → `Step 48（0.141）` → `Step 64（最终权重，0.080）`；
- **看点**：起训点 Stage 1 完全无碎屑，碎屑从 Stage 2 第 16 步开始萌芽并一路加重至第 64 步。

![图 3：实验 1 Stage 2 训练轨迹演变](../../diagnostics/exp1_stage2_trajectory_soccer.png)

#### 证据 1D：分布内时空高频实测与正反验证（非数值溢出，而是 1-pixel 通道高频跳变）

实测足球 Chunk 5–6 的潜变量统计：Stage 2 `max|z| = 3.85`（甚至低于干净 Stage 1 的 `4.14`），但 **帧间变化 `temp_diff` 在 Chunk 5 飙到 `1.87×`、Chunk 6 飙到 `2.14×`（`0.0817` vs `0.0383`）**，草坪局部空间高频 Laplacian 能量涨到 **`1.22×`**（4 号通道达 `1.44×`）。

**【图 4 · 实验 C（分布内高频机制的“消症状 + 造症状”双向验证，足球 `t=4.5s`）】**
- **实验 Setting**：在同一份 `Case 3c`（`seed=0`）原始潜变量上，分别做空间高频滤波（消症状）与正常范围内随机向量注入（造症状）；
- **4 个子图含义**：
  - **左上**：`Stage 2` 原始解码图（`max|z|=3.85`，草坪空间高频 `0.098`，满屏碎屑）；
  - **右上（消症状）**：对 `Stage 2` 仅在 Chunk 5–6（`f=15..20`）减掉 `0.55 × SpatialLaplacian(z)`（只压制 1-pixel 空间抖动、不改幅值范围）后再解码 → **草坪与球网褐黑碎屑大面积消退**；
  - **左下（造症状）**：往干净 `Stage 1` 草坪的 25 个 `1×1` 潜像素填入**严格限制在 `[-3.2, +3.2]` 内**的随机 16 通道向量（零极端尾部值）再解码 → **立刻复现出尖锐的 `4–10 px` 细碎飞屑**；
  - **右下**：`Stage 2` 在 `f=18..19` 的空间高频能量热力图 `SpatialLaplacian(z)²`（`60×104`），草坪与球网呈现大量分散的 1-pixel 尖刺；
- **看点**：证明碎屑源于完全在正常 `[-3.5, +3.5]` 分布内部的 1-pixel 时空高频潜码。

![图 4：实验 C 分布内高频双向验证](../../diagnostics/expC_in_distribution_hf_mechanism.png)

#### 证据 1E：30s 长视频同步验证（`[S2, S2, S2, S1]` 同时保住防漂移构图 + 清除海浪亮斑与雪地颗粒）

**【图 5 · 实验 2（30s 东京街景行走混合步）：验证 `[S2, S2, S2, S1]` 不丢抗漂移收益】**
- **实验 Setting**：MovieGen #0（**Case 4 东京霓虹街景行走**），`seed=0`，DeepForcing 30s 推理（42 chunks）；
- **行含义（从上到下）**：第 1 行 = 纯 Stage 1 `[S1,S1,S1,S1]`；第 2 行 = 纯 Stage 2 `[S2,S2,S2,S2]`；第 3 行 = **前 3 步 S2 + 仅最后 1 步 `32→0` 换 S1** `[S2,S2,S2,S1]`；第 4 行 = 前 2 步 S2 + 后 2 步 S1 `[S2,S2,S1,S1]`；
- **列含义（从左到右）**：`t = 0.5s`、`10.0s`、`20.0s`、`30.0s`；
- **看点**：第 3 行 `[S2,S2,S2,S1]` 全程 30s 完美保住全身构图与面部（彻底避开第 1 行 S1 的镜头跑偏切头），证明抗漂移核心作用在**前 3 步高噪声构图段**。

![图 5：实验 2 30s 东京行走混合步对照](../../diagnostics/exp2_30s_tokyo_hybrid.png)

**【图 6 · 实验 3C-1（30s Big Sur 海浪混合步）：仅换最后 1 步即把 `t=10s` 天空亮斑 100% 清零】**
- **实验 Setting**：MovieGen #3（无人机航拍 Big Sur 海岸海浪），`seed=0`，DeepForcing 30s 推理，4 行模型组合与 4 列时间点与图 5 完全一致；
- **看点**：对比第 2 行（纯 S2）与第 3 行（`[S2,S2,S2,S1]`）的 **`t = 10.0s`**——纯 S2 蓝天铺满数百个白/黄亮斑，仅把最后 1 步换成 S1 后 **`t = 10s` 天空亮斑 100% 清零**（20–30s 才受 S1 未经 Self-Forcing 的云雾漂移影响）。

![图 6：实验 3C-1 30s Big Sur 海浪混合步对照](../../diagnostics/exp3c_30s_waves_hybrid.png)

**【图 7 · 实验 3C-2（30s 雪地猛犸象混合步）：仅换最后 1 步即彻底消除 30s 雪地蓝白颗粒堆】**
- **实验 Setting**：MovieGen #1（**Case 6 雪地猛犸象**），`seed=0`，DeepForcing 30s 推理，4 行模型组合与 4 列时间点与图 5 完全一致；
- **看点**：第 1 行纯 S1 动物在 `10s` 后融化；第 2 行纯 S2 在 `20–30s` 地面崩成蓝白颗粒鹅卵石堆；**第 3 行 `[S2,S2,S2,S1]` 在 `t = 30s` 彻底消除颗粒伪影**，雪山与雪坡自然干净。

![图 7：实验 3C-2 30s 雪地猛犸象混合步对照](../../diagnostics/exp3c_30s_snow_hybrid.png)

---

### 2.2 结论二：大片低频平滑空背景最易爆微粒，密集刚性结构与真实动态纹理能吸收高频能量

**为什么只有特定场景爆碎屑**：
- 对比全部 10 个评测 Case：干净的街巷（砖墙石板）、酒吧（满屏桌椅酒瓶）、东京街（霓虹建筑行人）、海面游泳（波浪泡沫）都铺满了**刚性边缘或连续动态纹理**，低噪声高频推力落上去只会把边缘变锐、水花变扎实；
- 实测 `Exp 1` 中**海面游泳**的低噪声 `skip_u`（`sig=0.30` 时 `mean=1.238`，`34.3% > 1.5`）甚至**高于足球（`mean=1.162`）与飞盘（`mean=1.140`）**，但海面游泳 0 黑点，因为波浪泡沫天然吸收了高频能量；
- 相反，足球草坪、飞盘蓝天、海浪蓝天、蓝冠鸽浅景深虚化背景都存在**大片光滑无结构的空背景**，高频能量无处安放便泄放为离散微粒。

#### 证据 2：同权重同 Seed 的 Prompt 控制变量实验（换背景立即消碎屑）

**【图 8 · 实验 3B（同权重 Prompt 扰动，5s `Stage 2` 最终权重 `seed=0`）】**
- **实验 Setting**：固定使用**同一个 `Stage 2` 权重（`stage2_final.pt`）**、同一个 **`seed=0`**、4-NFE 无 CFG，仅修改输入文本 Prompt；
- **行含义（从上到下，5 组对照 Prompt）**：
  1. **第 1 行（足球原 Prompt · 强动作+空草坪）**：原 VBench #175 射门提示词（对照：草坪爆黑点，`late_td=0.080`）；
  2. **第 2 行（足球改静态 Prompt）**：改为“两名球员平静站立在草地上、静机位”（`late_td=0.050`）；
  3. **第 3 行（飞盘原 Prompt · 强动作+蓝天草坪）**：原 VBench #187 扔接飞盘提示词（对照：天空草坪爆黑点）；
  4. **第 4 行（飞盘改静态 Prompt）**：改为“穿白 T 恤黑短裤的人在阳光公园平静站立、静机位”；
  5. **第 5 行（足球改密集结构背景）**：保留“绿衣球员射门”强动作词，仅把背景改为“砖墙、涂鸦、建筑、围栏和观众环绕的街头球场”（`late_td=0.713`）；
- **列含义（从左到右）**：`t = 0.5s`、`t = 2.5s`、`t = 4.5s`；
- **看点**：① **第 5 行把空草坪换成密集砖墙建筑后，砖墙/建筑区 0 碎屑、`t=4.5s` 全图干净**，且球员真正跑动起来；② 第 2 行足球改静态后黑点也消失；③ 但第 4 行公园改静态后在浅景深背景+纯黑短裤上仍爆出黄白散景粒子（详见第四节修正项）。

![图 8：实验 3B 同权重 Prompt 扰动实验](../../diagnostics/exp3b_prompt_swap_stage2.png)

---

### 2.3 结论三：1.3B 教师容量上限 vs 4-NFE 蒸馏误差的责任切割（含 5s 动态偏保守原因）

**核心区分**：
- **1.3B 教师自身上限（轨迹忠实 FlowMap 原样继承）**：足球没踢门、长颈鹿偏静态、过饱和卡通色调、画面底部黑边/假水印。相比之下，对照基线 `Official CF DMD†` 在 Stage 3 使用 **14B 双向大教师**重新洗过分布，因此交互动作、动物解剖与写实摄影感高出一个量级。
- **4-NFE 因果大跨步蒸馏引入的误差**：长颈鹿在 `t=4.5s`（Chunk 5–6）迈步时多出第五条腿（单向因果无未来视野 + 低噪声精修只剩最后 1 步 `32→0`，来不及解开四肢遮挡歧义），以及飞盘退化成圆球。
- **全量 5s `Dynamic Degree`（`75.0` vs 论文 `88.3`）偏保守的 3 层叠加**：① 替代训练数据 `worstcoder/Wan_datasets` 2,560 条中静态/缓推占比偏高，既拉低 Stage 1 动态先验，又使 Stage 0 标定标准差 $\sigma$ 偏小；② $\pi$-Flow Eq. (4) MSE 模仿损失（[`piflow_loss.py:128`](../../ar_flowmap/losses/piflow_loss.py#L128)）在仅 64+64 步下存在条件期望均值回归效应；③ VBench `Dynamic Degree` 的 RAFT 二值硬阈值对固定机位局部动作（如长颈鹿弯脖子）判 `0`。

#### 证据 3A：Case 3d 长颈鹿饮水原片对比

**【图 9 · 5s 评测集原片对比（Case 3d 长颈鹿饮水）】**
- **实验 Setting**：VBench #326（`a giraffe bending down to drink water from a river`），`seed=0`，均 4-NFE 无 CFG；
- **行含义（从上到下）**：第 1 行 = **Ours Stage 2**；第 2 行 = **Ours Stage 1**；第 3 行 = **Official CF DMD（14B）**；
- **列含义（从左到右）**：`t = 0.5s`、`2.5s`、`4.5s`；
- **看点**：Stage 2 的 5 个种子全部判 `Dynamic Degree=0`，且 `t = 4.5s` 长出**第五条腿**、色调过饱和；下排 14B DMD 四肢解剖准确、摄影质感写实。

![图 9：Case 3d 长颈鹿饮水三模型对比](../../outputs/p0_causal_forcing_piflow/eval_extra_5s/grids/grid_5s_bad_giraffe.png)

#### 证据 3B：32 步原始 1.3B AR 教师直接对照（一图切清责任）

**【图 10 · 实验 3A（原始 1.3B AR 教师 `ar_diffusion.pt` 32 步推理对照）】**
- **实验 Setting**：未做任何少步蒸馏的冻结教师 **`ar_diffusion.pt`**，标准 **32 步 Euler + CFG `w=5.0`（64 NFE）**、`shift=6.0`、`seed=0`；
- **行含义（从上到下，4 个 5s 评测样本）**：第 1 行 = **Case 3b 海面游泳**；第 2 行 = **Case 3c 足球射门**；第 3 行 = **对照样本：公园扔接飞盘**；第 4 行 = **Case 3d 长颈鹿饮水**；
- **列含义（从左到右）**：`t = 0.5s`、`2.5s`、`4.5s`；
- **看点**：① 原始教师在足球/飞盘上 **0 碎屑**；② 原始教师足球本身就没射门（`late_td=0.025`）、长颈鹿本身就慢动+过饱和卡通色调（归因于 1.3B 教师上限）；③ 原始教师的长颈鹿是**完好 4 条腿**、飞盘是**真扁平飞盘**（归因于 4-NFE 蒸馏损失）。

![图 10：实验 3A 32 步原始 1.3B AR 教师输出](../../diagnostics/exp3a_teacher_32step.png)

---

### 2.4 结论四：30s 蓝冠鸽黑球源自 1.3B/Stage 1 自身长程空间高频失稳，以及与 14B DMD 的本质权衡

**核心机理**：
- 与足球/雪地/海浪不同，**Case 7（蓝冠鸽）在完全没有抗漂移的 `Pure S1` 上，`t = 10s` 就已经满屏黑斑**；Stage 2 实际是把爆发从 `10s` 延后到了 `20s`。
- 42-chunk 指标演化曲线显示，蓝冠鸽崩塌全程 `max|z|` 反而从 `4.5` 下降到 `3.5`，真正单调暴涨 `2.4–2.9×` 的只有**空间高频能量 `Spatial HF`**——这是 5s 训练窗口外推到 30s（6× 时长）时，1.3B 因果模型自身在浅景深单色背景上的高频自回归失稳。
- **与 14B DMD 的 Pareto 权衡（对应论文 Table 2 & Section 6）**：`CF DMD†`（逆 KL + 14B 双向教师）是 **mode-seeking（模式聚焦）**，牺牲 5s 跨种子多样性（V-JEPA 2 低 12.8%）换取 30s 强稳态（`ΔIQ = −2.19`）；纯 1.3B AR FlowMap 是 **trajectory-faithful（轨迹忠实）**，保留了高多样性且训练极轻，但 30s 极长程必然部分暴露 1.3B 教师自身的退化上限（`ΔIQ = −4.71`）。

#### 证据 4A：Case 7 蓝冠鸽原片对比（Pure S1 在 10s 已爆发）

**【图 11 · 30s 评测集原片对比（Case 7 蓝冠鸽特写）】**
- **实验 Setting**：MovieGen #6（蓝冠鸽特写），`seed=0`，DeepForcing KV-Cache（`local_attn_size=21, sink=10, budget=16, recent=4`）30s 推理，均 4-NFE 无 CFG；
- **行含义（从上到下）**：第 1 行 = **Ours Stage 2**；第 2 行 = **Ours Stage 1**；第 3 行 = **Official CF DMD（14B）**；
- **列含义（从左到右）**：`t = 0.5s`、`10.0s`、`20.0s`、`30.0s`；
- **看点**：第 2 行 Stage 1 在 `10s` 已布满黑斑；第 1 行 Stage 2 在 `10s` 明显推迟了爆发，但 `20–30s` 仍被黑球淹没；第 3 行 14B DMD 全程干净。

![图 11：Case 7 30s 蓝冠鸽三模型对比](../../outputs/p0_causal_forcing_piflow/eval_30s_16p/grids_30s/long30s_badcase_pigeon.png)

#### 证据 4B：30s 连续 42-chunk 潜变量指标演化曲线（干净 30s vs 崩塌 30s）

**【图 12 · 实验 2（30s 全程 42-chunk 潜变量指标演化曲线：东京行走 vs 蓝冠鸽）】**
- **实验 Setting**：记录实验 2 中 4 种采样组合（**蓝线** = 纯 S1、**橙线** = 纯 S2、**绿线** = `[S2,S2,S2,S1]`、**红线** = `[S2,S2,S1,S1]`）在连续 42 个 chunk（横轴 `0 → 31s`）上的潜空间统计曲线；
- **行含义**：**上排** = Case 4 东京霓虹行走（30s 干净对照）；**下排** = Case 7 蓝冠鸽特写（30s 黑球崩塌）；
- **列含义（从左到右）**：**左列** = 每 chunk 最大幅值 `max|z|`；**中列** = 每 chunk 空间高频能量 `SpatialLaplacian(z)²`；**右列** = 每 chunk 帧间变化 `|z[f]−z[f−1]|²`；
- **看点**：下排蓝冠鸽崩塌时，左列 `max|z|` 反而从 `4.5` 跌到 `3.5`，而中列 `Spatial HF` 单调暴涨（蓝线 S1 在 4s 内飙升 `2.9×`，橙线 S2 延缓后仍爬升 `2.4×`）；上排干净的东京行走中列 `Spatial HF` 全程稳中有降（`0.13 → 0.105`）。

![图 12：实验 2 30s 42-chunk 潜变量演化曲线](../../diagnostics/exp2_30s_curves.png)

---

## 三、可落地的优化抓手（按优先级排序）

| 优先级 | 针对的 Badcase 现象 | 对应源码位置 | 具体改动方案 | 预期收益 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | 5s 足球/飞盘碎屑、30s 海浪亮斑与雪地颗粒堆 | [`guided_teacher.py:143`](../../ar_flowmap/guidance/guided_teacher.py#L143) & [`uncertainty_head.py:218`](../../ar_flowmap/models/uncertainty_head.py#L218) | ① **按噪声级衰减抗漂移尺度 $\gamma(\sigma)$**：高噪声构图段（$\sigma > 0.65$）保持 $\gamma = 5$ 稳构图，低噪声精修段（如最后 1 步 `32→0`）衰减至 $\gamma = 1$（已在图 2/5/6/7 通过 `[S2,S2,S2,S1]` 直接验证有效）；<br>② 给 $u_p$ 设柔和上界，防止低噪段 73–82% patch `u_p > 1.0` 外推 | 消除低噪声高频碎屑与雪地过锐化，同时完整保留 30s 防漂移构图 |
| **P1** | 30s 浅景深单色背景长程高频失稳（Case 7 蓝冠鸽） | [`sample_30s_deepforcing.py:103`](../../ar_flowmap/inference/sample_30s_deepforcing.py#L103) | 写回 KV-Cache 前对高空间高频分量（Laplacian）做轻微阻尼，或在 Stage 2 中加入长于 5s 的自回归 rollout 训练 | 抑制浅景深单色背景 15–30s 空间高频级联爬升 |
| **P1** | 5s `Dynamic Degree` 偏低（75.0 vs 88.3，Case 3d） | [`train_uncertainty.py:76`](../../ar_flowmap/trainers/train_uncertainty.py#L76) & [`stage1_piflow.py:318`](../../ar_flowmap/trainers/stage1_piflow.py#L318) | 过滤 `worstcoder/Wan_datasets` 中的纯静态分片，在高动态子集上重做 Stage 0 64-bin 标定与 Stage 1 蒸馏 | 修正低噪段 `u_p` 偏高基线并拉高 5s 动态先验 |
| **P2** | 复杂交互语义失败 / 第五条腿 / 黑边水印（Case 3c/3d） | [`configs/p0_causal_forcing_piflow.yaml`](../../configs/p0_causal_forcing_piflow.yaml#L6) | 更换更强 AR 教师底座（如论文另一条线 `Causal-rCM` 或更大参数量因果 AR 教师），而非在 1.3B 上继续加码引导 | 从源头抬高语义、解剖结构与画质上限 |

---

## 四、附录：排查过程中被实验证伪/修正的 3 个直觉假设

记录这些“看似合理但被实测推翻”的猜测，避免后续再花时间做无效尝试（如给潜变量加 `clamp` 或盲改 DeepForcing PC）：

---

### 证伪 ①：“黑点是潜变量冲到 `±10` 极端尾部把 VAE 解崩了，加 `clamp` 就能消除” → 彻底证伪

- **实验 A（正向极端值注入）**：人为把潜变量拉到 `±10`，Wan2.1 VAE 解码出来的是 **`14–40 px` 的实心圆角大方块**，与 Case 3c 里 `3–8 px` 的分散细碎屑形态完全不同；
- **实验 B（真实潜变量检测 + `clamp` 干预）**：实测 Case 3c `Stage 2` Chunk 6 的 `max|z| = 3.85`（甚至低于干净 `Stage 1` 的 `4.14`），`|z| > 4` 的元素为 **0 个**；直接 `z.clamp(-3.5, 3.5)` 重解码后，**所有碎屑纹丝不动**。

**【图 13 · 实验 A（向 Wan2.1 VAE 潜空间注入 `±10` 极端值的解码形态测试）】**
- **实验 Setting**：在干净 `Stage 1` 足球草坪潜变量（`f=18`）的 4 个位置注入 `±10` 后经 `Wan2.1_VAE` 解码，展示以注入点为中心的 `96×96 px` 局部放大；
- **列含义（从左到右，4 种注入尺度）**：第 1 列 = `1×1` 潜像素（仅 2 通道）；第 2 列 = `1×1` 潜像素（全 16 通道，`8×8 px`）；第 3 列 = `2×2` 潜像素（1 个 DiT patch，`16×16 px`）；第 4 列 = `4×4` 潜像素（`2×2` 个 patch，`32×32 px`）；
- **行含义（从上到下）**：第 1 行 = 注入 `-10` 解码 RGB；第 2 行 = 注入 `+10` 解码 RGB；第 3 行 = `|-10 解码图 − 干净原图|` 像素差热力图；
- **看点**：真正的极端尾部溢出解出来是 `14–40 px` 实心圆角大糊块，而不是真实 Badcase 的细碎点。

![图 13：实验 A Wan2.1 VAE 极端值注入测试](../../diagnostics/expA_vae_outlier_injection.png)

**【图 14 · 实验 B（Case 3c 足球 `t=4.5s` 原始潜变量检测与 `clamp` 干预）】**
- **实验 Setting**：直接读取 `Case 3c`（`seed=0`）`Stage 1` 与 `Stage 2` 的原始生成潜变量，检验 Chunk 6（`t=4.5s`）幅值分布与截断干预效果；
- **6 个子图含义**：
  - **左上**：`Stage 1` 原始解码图（干净，`max|z|=4.14`）；
  - **中上**：`Stage 2` 原始解码图（满屏碎屑，但 `max|z|=3.85`，`|z|>4` 为 0）；
  - **右上 / 左下**：`Stage 2` 与 `Stage 1` 在 `f=18..19` 的通道最大幅值热力图 `max_c |z|`（`60×104`），均无极端亮点；
  - **中下**：仅替换 `|z|>4.0` 元素的重解码图（0 个元素被替换，无变化）；
  - **右下**：强行截断 `z.clamp(-3.5, 3.5)` 的重解码图 → **碎屑完全未消除**；
- **看点**：证实 `z.clamp` 截断对这类碎屑完全无效。

![图 14：实验 B Case 3c 原始潜变量检测与 clamp 干预](../../diagnostics/expB_real_badcase_forensics.png)

---

### 证伪 ②：“蓝冠鸽 30s 黑球是 DeepForcing Participative Compression 锁死噪点造成的” → 证伪

**【图 15 · 实验 3D（30s 蓝冠鸽 DeepForcing KV-Cache 策略消融）】**
- **实验 Setting**：MovieGen #6（**Case 7 蓝冠鸽**），固定使用纯 `Stage 2` 权重（`stage2_final.pt`）、`seed=0`，局部窗口固定 `local_attn_size=21` 潜帧，仅改变 Sink 与 Participative Compression（PC）配置；
- **行含义（从上到下，4 种 KV-Cache 策略）**：
  1. **第 1 行（默认 DeepForcing）**：`sink=10` 帧 + 开启 PC（`budget=16, recent=4`）；
  2. **第 2 行（缩小 Sink + 开 PC）**：`sink=3` 帧 + 开启 PC（`budget=16, recent=4`）；
  3. **第 3 行（彻底关闭 PC · 纯滑动窗口）**：`sink=3` 帧 + 关闭 PC（`budget=21, recent=18`，不按注意力分数删选 token）；
  4. **第 4 行（无 Sink + 无 PC）**：`sink=0` + 关闭 PC（`budget=21, recent=21`）；
- **列含义（从左到右）**：`t = 0.5s`、`10.0s`、`20.0s`、`30.0s`；
- **看点**：第 3 行彻底关掉 PC 后，`t=10s` 依然起黑斑、`20–30s` 依然出现黑点（PC 只是略加重鸟胸聚集密度，并非起爆原因）；第 4 行关掉 Sink 直接崩成花屏。

![图 15：实验 3D 30s 蓝冠鸽 KV-Cache 消融](../../diagnostics/exp3d_pigeon_kv_ablation.png)

---

### 部分修正 ③：“必须存在高运动 Prompt 失配才会爆微粒” → 仅为加剧项，非唯一必要条件

- 回看 **图 8（实验 3B）第 2 行 vs 第 4 行**：
  - 足球去掉强动作词改成静态站立（第 2 行）后，草坪黑点确实消失（`late_td` 从 `0.080` 降到 `0.050`）；
  - 但公园飞盘去掉动作词改成**完全静态站立**（第 4 行）后，在浅景深虚化背景与纯黑短裤上依然爆出大量黄白色散景粒子——说明**只要低噪声段高频推力过强且存在平滑虚化/纯色背景，哪怕静态 Prompt 也可能触发微粒幻觉**。
