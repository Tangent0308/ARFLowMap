# AR Video FlowMap Distillation 复现计划与实施路线图

> **目标论文**：*Analyzing and Improving FlowMap Distillation of Autoregressive Video Models* (arXiv:2611.31164v1, Nov 23, 2026)  
> **作者**：Yong-Hyun Park, Guande He, Joon Hyeok Kim, Hansheng Chen, Kaifan Yu, Chaoqi Luo, Xun Huang, Jiatao Gu (UPenn / Roblox / Stanford)  
> **Project Page**：https://enkeejunior1.github.io/ar-video-flowmap/  
> **本地论文路径**：`/opt/tiger/tanyue/2611.31164v1.pdf`  
> **开发工作路径**：`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap`

---

## 0. Fast-Track P0 最高优先级复现方案（时间紧迫版）

考虑到时间紧张，优先集中全部精力跑通**收益最高、训练最快、论文核心消融全部覆盖**的单一主线：

- **选定 Teacher**：**Causal Forcing 1.3B Chunk-wise AR Teacher**（`zhuhz22/Causal-Forcing` → `chunkwise/ar_diffusion.pt`）
  - 原因 1：直接兼容 `thu-ml/Causal-Forcing` 原生 Causal Wan2.1 代码与 KV-Cache，零权重映射风险；
  - 原因 2：batch size 为 32（仅为 Causal-rCM 的一半，速度快 2×）；
  - 原因 3：论文全部核心消融（Tables 3, 4, 5, 6, 7）均在 Causal Forcing Base 上汇报，且 **CFG-only (81.61) → Ours (84.76)** 的增益高达 **+3.15 VBench**，信号最清晰。
- **选定 FlowMap 目标**：**$\pi$-Flow（$K=128$ 离散速度策略）**
  - 原因：Stage 1 仅 **64 updates** + Stage 2 仅 **64 updates** = **128 步**（比 CD/MeanFlow 的 4,000 步快 31×），且取得全论文最佳指标（VBench Total **84.76**, Quality **85.83**, Dynamic **88.3**, V-JEPA 2 Cos **0.0964** > 14B DMD 的 0.0745）。
- **选定 Stage 1 数据**：直接拉取公开的 `worstcoder/Wan_datasets` (`Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K`) 前 **10 个 shard**（~21.5 GB，约 4,000–5,000 条真实 Wan2.1-14B 合成潜变量，已远超 Stage 0 Uncertainty Head 所需的 4,000 样本与 Stage 1 所需的 `64 × 32 = 2,048` 样本；避免 `Causal-Forcing-data` 401 权限问题与 300 GB ODE 数据下载开销）。
- **P0 最精简闭环实验清单**：
  1. **Step 0**：环境 + 最小资产下载 + Teacher 32×2 基线验证 + 官方 `causal_forcing.pt` 评测基线对齐。
  2. **Step 1**：Uncertainty Head 训练（500 步）+ 64-bin $(\mu,\sigma)$ 标定 + 零训练诊断（校验 $\mathbb{E}[u_p]\approx 0.61$、Fig. 5 热力图、Fig. 4/10 $C_v$ 曲线锁定 block $\ell=10$）。
  3. **Step 2**：$\pi$-Flow Stage 1（64 步，Motion-Aware Guidance，验收对齐 Table 7: **~84.01**）。
  4. **Step 3**：$\pi$-Flow Stage 2（64 步，Anti-Drifting $n=5, \gamma=5$ + Motion-Aware $w=5$，验收对齐 Table 1: **~84.76** / Quality **~85.83** / Dynamic **~88.3** / V-JEPA 2 **~0.0964**）。
  5. **Step 4（关键对照，视剩余时间执行）**：Stage 2 `-anti-drifting` ($\gamma=1$, Table 6: 84.35) 与 `-both / CFG-only` (Table 6: 81.61)，以及 Deep Forcing 30 s 漂移对比（Table 4: $\Delta\text{IQ}$ `-4.94` vs `-7.79`）。

---

## 1. 开源代码现状调研与开发策略

### 1.1 官方代码状态确认
- 经核查 Project Page (`https://enkeejunior1.github.io/ar-video-flowmap/`)、作者 GitHub 主页 (`https://github.com/enkeejunior1`) 及对应仓库 (`https://github.com/enkeejunior1/ar-video-flowmap`)：
  - 官方页面标注 **`Code, soon`**，`enkeejunior1/ar-video-flowmap` 仓库目前仅包含静态 GitHub Pages 网页资源（`index.html`, `css/`, `js/`, `figures/`, `media/`），**尚未开源正式训练与评测代码**。
  - 因此，本工作需要**依据论文正文与附录 C 的实现细节自行复现**。

### 1.2 可直接复用的上游开源代码与公开资产
虽然本文未开源最终代码，但论文所依赖的 **AR Teachers、基础骨干网络、训练数据、长视频 KV-Cache 管理及早期原型参考** 几乎全部已有官方开源实现，可直接作为可靠基座，避免重复造轮子：

| 类别 | 上游仓库 / HuggingFace 资产 | 复用价值 |
| :--- | :--- | :--- |
| **Causal Wan2.1 基座 + Teacher A** | [`thu-ml/Causal-Forcing`](https://github.com/thu-ml/Causal-Forcing)<br>[`zhuhz22/Causal-Forcing`](https://huggingface.co/zhuhz22/Causal-Forcing) | 提供 chunk-wise Causal Wan2.1-1.3B 骨干、KV-Cache 推理/自回归训练管线、FSDP 基础设施、Causal Forcing 1.3B AR Teacher (`chunkwise/ar_diffusion.pt`) 及官方 DMD 对照权重 (`chunkwise/causal_forcing.pt`) |
| **Teacher B + 合成数据 (250K)** | [`NVlabs/rcm`](https://github.com/NVlabs/rcm)<br>[`worstcoder/rcm-Wan`](https://huggingface.co/worstcoder/rcm-Wan)<br>[`worstcoder/Wan_datasets`](https://huggingface.co/datasets/worstcoder/Wan_datasets) | 提供 Causal-rCM chunkwise (`c3-3`) 1.3B AR Teacher (`Causal_rCM_Wan2.1_T2V_1.3B_480p_TF_Diffusion_c3-3.pt`)、官方对照权重（`TF-sCM_c3-3.pt`, `TF-sCM-init_SF-DMD_c3-3_step4.pt`）以及 250K Wan2.1-14B 合成视频潜变量 |
| **合成数据 (6K 轻量验证)** | [`zhuhz22/Causal-Forcing-data`](https://huggingface.co/datasets/zhuhz22/Causal-Forcing-data) | 6K 合成干净潜变量，适合 Phase 1–2 快速验证与调试 |
| **基础 Wan2.1 组件** | [`Wan-AI/Wan2.1-T2V-1.3B`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) 或 [`worstcoder/Wan`](https://huggingface.co/worstcoder/Wan) | 提供 `Wan2.1_VAE.pth`、`umT5-XXL` 文本编码器及负向提示嵌入 |
| **一作早期 π-Flow 原型参考** | [`enkeejunior1/self-forcing`](https://github.com/enkeejunior1/self-forcing) (`trainer/piflow.py`, `model/piflow.py`) | 论文一作于 2026 年 2 月开发的 Self-Forcing + π-Flow 原型（注：原型使用 GMM/DX 策略头，**最终论文改用 PDD [33] 风格的 $K=128$ 离散速度策略头**，可参考其 Self-Forcing 集成结构） |
| **Self-Forcing 提示词与基线** | [`guandeh17/Self-Forcing`](https://github.com/guandeh17/Self-Forcing)<br>[`gdhe17/Self-Forcing`](https://huggingface.co/gdhe17/Self-Forcing) | Stage 2 训练用扩展 VidProM 提示词 (`vidprom_filtered_extended.txt`)、5 s 评测用 946 条扩展 VBench 提示词及官方 `self_forcing_dmd.pt` 基线 |
| **30 s 长视频 KV-Cache 评测** | [`cvlab-kaist/DeepForcing`](https://github.com/cvlab-kaist/DeepForcing) | 论文 30 s 评测直接采用 Deep Forcing（Deep Sink + Participative Compression）KV-Cache 策略及 128 条 MovieGen prompts |

**总体开发策略**：以 `thu-ml/Causal-Forcing`（继承自 `Self-Forcing` + `Wan2.1`）的 Causal Wan2.1 模型与 FSDP 框架作为统一底座，增加对 `Causal-rCM` 权重的加载适配器，在此之上干净地实现本文核心模块（Uncertainty Head、Motion-Aware Guidance、Online Drift Model、Anti-Drifting Guidance、以及 π-Flow / CD / MeanFlow 三种两阶段 FlowMap 蒸馏器）。

---

## 2. 论文核心方法与数学细节拆解

### 2.1 问题设定与流匹配约定（Section 3 & 5.1）
- **视频潜在表示**：81 像素帧、$832 \times 480$ 分辨率、16 FPS（5 秒），经 Wan2.1 VAE 编码为 $21$ 个潜变量帧，形状 `[B, 21, 16, 60, 104]`（或 `[B, 16, 21, 60, 104]`）。
- **分块自回归（Chunk-wise AR）**：将 21 潜变量帧均匀划分为 **$L = 7$ 个 chunks**，每个 chunk 含 **3 个潜变量帧**（$x_0 = (x_0^1, \dots, x_0^7)$），chunk $i$ 通过因果 KV-Cache 条件化在历史 $x_0^{<i}$ 上。
- **Rectified Flow / Flow Matching 约定**：
  $$x_t^i = (1 - t) x_0^i + t x_1^i, \quad x_1^i \sim \mathcal{N}(0, I), \quad t \in [0, 1] \text{（}t=0\text{ 为干净，}t=1\text{ 为纯噪）}$$
  AR Teacher $v_\phi(x_t^i, t \mid x_0^{<i})$ 预测速度目标 $x_1^i - x_0^i$。
- **概率流 ODE 与 FlowMap**：从较噪时刻 $s$ 到较干净时刻 $t$（$0 \le t < s \le 1$）：
  $$\Phi_{t \leftarrow s}(x_s^i \mid x_0^{<i}) = x_s^i - \int_t^s v^\star(x_\tau^i, \tau \mid x_0^{<i})\, d\tau$$
- **Teacher 推理与时间步 Shift**：评测 Teacher 使用 **32 步 Euler + CFG（$32 \times 2 = 64$ NFE）**，时间步偏移系数 **`shift = 6`**：
  $$\sigma(u) = \frac{6 u}{1 + 5 u}, \quad u \in [0, 1]$$
- **Student 推理**：每 chunk 固定 **4 NFE**，**推理阶段不使用任何 Guidance**（Guidance 已在蒸馏时吸收到 Student 中）。

### 2.2 独立 AR FlowMap 蒸馏的两大瓶颈（Section 4.1 & Appendix B）
1. **滚动漂移（Rollout Drift）**：Stage 1（Teacher-Forcing）用真实历史 $x_0^{<i}$，测试时暴露偏差会逐 chunk 累积。进入 Stage 2（Self-Forcing）使用学生自生成历史 $\hat{x}_0^{<i}$ 时，与 SF-DMD 用双向大模型全局打分不同，AR Teacher $v_\phi(x_t^i, t \mid \hat{x}_0^{<i})$ 仅在干净历史上训练过，面对已漂移的历史只会“顺着漂移继续生成”，无法给出纠偏监督信号。
2. **运动区域的高复杂度速度场（Complex Velocity Field on Motion Patches）**：Proposition 1 证明，高后验不确定度 $\Sigma_t = \operatorname{Cov}(x_0 \mid x_t)$ 迫使速度场 Jacobian 范数下界增大：
   $$\|\nabla_{x_t} v\|_{\text{op}} \ge \frac{1-t}{t^3}\|\Sigma_t\|_{\text{op}} - \frac{1}{t}, \qquad \mathbb{E}[\|r\|^2 \mid x_t] = \frac{1}{t^2}\operatorname{tr}\Sigma_t$$
   从第 2 个 chunk 开始，静态背景已被历史帧锁定，后验不确定度集中在运动物体 patch 上；同时文本提示几乎不包含帧间细粒度运动信息，因此标准 CFG 在第 2 chunk 之后**无法平滑速度场**（Figure 4b），导致少步 FlowMap 学生在运动区域出现模糊和畸变。

### 2.3 机制一：Anti-Drifting Guidance（Section 4.2 & Appendix C.4）
- **核心思想**：在线训练一个辅助漂移模型（Drift Model）$v_\psi$ 来拟合学生自生成 rollout 上的转移分布，再将其作为负向引导分支，把 Teacher 的预测推向“远离学生漂移”的方向。
- **初始化与训练目标**：
  - 在 Stage 2 开始时，令 $v_\psi \leftarrow v_\phi$（从 AR Teacher 复制初始化，保证初始步 $v_\phi - v_\psi = 0$，引导平滑启动）。
  - 仅在学生 rollout 的**非首块（$i > 1$）**上以标准 flow-matching loss 在线训练：
    $$\mathcal{L}_\psi = \mathbb{E}\left\| v_\psi\!\left((1-t)\hat{x}_0^i + t x_1^i,\; t \mid \hat{x}_0^{<i}\right) - \left(x_1^i - \hat{x}_0^i\right) \right\|^2 \qquad (i > 1)$$
- **每步更新节奏（Appendix C.4）**：
  1. 用当前 Student $\theta$ 执行一次自回归 rollout，并用当前冻结的 $v_\psi$ 计算引导目标 $v^\star$ 更新 Student $\theta$（1 步）。
  2. 紧接着对 $v_\psi$ 执行 **$n$ 步 Adam 更新**：
     - 第 1 步：直接复用刚才用于更新 Student 的那批 rollout 数据 $(\hat{x}_0^i, \hat{x}_0^{<i})$；
     - 后 $n - 1$ 步：使用**更新后的 Student** 在 `torch.no_grad()` 下重新生成新 rollout，逐次更新 $v_\psi$。
  - 更新频次与学习率：$\pi$-Flow 使用 $n = 5$、`lr_drift = 2e-6 / n = 4e-7`；CD 与 MeanFlow 使用 $n = 1$、`lr_drift = 2e-6`。
- **引导形式**：$v_\phi$ 与 $v_\psi$ 均以**正向文本条件**在 $(x_t^i, t \mid \hat{x}_0^{<i})$ 处求值，引导尺度 **$\gamma = 5$**，**仅对 $i > 1$ 生效**（第 1 个 chunk 无历史漂移，保持 $\gamma = 1$）。

### 2.4 机制二：Motion-Aware Guidance（Section 4.3 & Appendix C.3）
- **Uncertainty Head 架构**：
  - 挂接在冻结的条件 AR Teacher $v_\phi$ 的 **block $\ell = 10$** 输出特征上（必须 `.detach()`，不反传进 Teacher）。
  - 结构为**单层 frame-local Transformer layer**：每个 chunk 3 潜帧，每帧空间划分为 $30 \times 52 = 1560$ 个 patch（每个 patch 对应 $2 \times 2$ latent pixels）；在帧内 1560 个 token 之间做局部自注意力（reshape `[B, F_c, N_p, D]` $\to$ `[B*F_c, N_p, D]`），再经线性头输出每个 patch 的标量对数不确定度 $\hat{u}_p$。
- **Uncertainty Head 预训练（Stage 0）**：
  - 在干净视频潜变量 $(x_0^i, x_0^{<i})$ 上，计算冻结条件 Teacher 的流匹配残差 $r = v_\phi(x_t^i, t \mid x_0^{<i}) - (x_1^i - x_0^i)$，并求每个 $2 \times 2$ patch 内所有通道和空间像素的均方残差 $e_p$。
  - 使用异方差高斯负对数似然（Kendall & Gal 2017）训练：
    $$\mathcal{L}_{\text{unc}} = \frac{1}{2}\left( e_p \exp(-\hat{u}_p) + \hat{u}_p \right)$$
  - 训练步数：**500 updates**，**batch size = 8**（每个 AR Teacher 各自训练一个轻量头，耗时仅数分钟）。
- **蒸馏期平滑与归一化**：
  1. 对每帧 $30 \times 52$ 的 $\hat{u}_p$ 网格施加 **$3 \times 3$ 空间均值池化**（`AvgPool2d(kernel_size=3, stride=1, padding=1)`）得到 $\tilde{u}_p$。
  2. 预先在验证集上对 **每个 chunk 索引 $i \in \{1,\dots,7\}$ $\times$ 64 个噪声水平** 统计 $\tilde{u}_p$ 的均值 $\mu(i, t_k)$ 与标准差 $\sigma(i, t_k)$；蒸馏中对任意 $t$ 在相邻噪声点间做线性插值。
  3. 计算 patch 级软跳跃权重：
     $$u_p = \max\!\left(0,\; \bar{u} + \sigma_u \frac{\tilde{u}_p - \mu(i, t)}{\sigma(i, t)}\right), \qquad \bar{u} = \sigma_u = 0.5$$
     > **关键细节验证**：公式**仅在 0 处下截断，不在 1 处上截断**（因为若对称截断在 $[0,1]$，均值应保持 $0.5$，而论文明确报告裁剪后均值上升为 **`0.61`**，这正好来自保留 $u_p > 1$ 的高运动区强外推）。可将裁剪后实测均值 $\approx 0.61$ 作为直接校验指标。
- **Patch-wise Soft Skip（Eq. 1 & Figure 6）**：
  - 在评估 **CFG 负向提示分支 $v_\phi^-$** 的 block $\ell = 10$ 时，使用正向分支算出的 $u_p$ 混合该层的输入特征 $z_{\text{skip}}$ 与输出特征 $z_{\text{no-skip}}$：
    $$z = z_{\text{no-skip}} + u \odot \left(z_{\text{skip}} - z_{\text{no-skip}}\right) = (1 - u)\odot z_{\text{no-skip}} + u \odot z_{\text{skip}}$$
  - 当 $u_p = 0$（静态背景）时退化为标准 CFG；当 $u_p$ 较大（运动前景）时施加更强的 Skip-Layer Guidance，在所有 chunks（$i = 1, \dots, 7$）以及 Stage 1 / Stage 2 全程启用。

### 2.5 组合引导公式与两阶段蒸馏（Section 4.4）
统一目标速度（Eq. 2）：
$$v^\star(x_t^i, t \mid c_{\text{hist}}) = v_\phi + (w - 1)\left(v_\phi - v_\phi^-\right) + (\gamma - 1)\left(v_\phi - v_\psi\right)$$
- **Stage 1（Teacher-Forcing）**：$c_{\text{hist}} = x_0^{<i}$（来自 Wan2.1-14B 合成干净视频潜变量），$w = 5$，$\gamma = 1$（仅启用 Motion-Aware Guidance）。
- **Stage 2（Self-Forcing）**：$c_{\text{hist}} = \hat{x}_0^{<i}$（学生在扩展 VidProM prompts 上自回归 rollout 生成的历史），$w = 5$；对 chunk $i=1$ 设 $\gamma = 1$，对 chunk $i > 1$ 设 $\gamma = 5$（同时启用 Motion-Aware + Anti-Drifting Guidance）。

### 2.6 三种 FlowMap 蒸馏目标与超参数汇总（Appendix C.2 & C.5）

#### (A) $\pi$-Flow（Lagrangian Self-Distillation, LSD — **核心主力，优先级 P0**）
- **策略参数化（借鉴 PDD [33] 离散速度策略）**：
  - 保留 Wan2.1-1.3B 主干不变，将最终输出线性头（`dim=1536 -> 2*2*16=64`）扩展 $K = 128$ 倍，为 **$K = 128$ 个固定噪声区间** $[\tau_j, \tau_{j+1}]$ 分别预测一个速度向量 $\pi_\theta(j \mid x_s^i, s, c_{\text{hist}})$。
  - 初始化：将原 Teacher 最终线性头权重复制 128 份，保证初始策略与 Teacher 完全一致。
  - 闭式积分 rollout：给定源时刻 $s = \tau_b$ 与目标时刻 $t = \tau_a$（$a < b$），无需 JVP 或多步网络调用，一次前向即可闭式计算中间态：
    $$\hat{x}_t^i = \Phi_{t \leftarrow s}^\theta(x_s^i \mid c_{\text{hist}}) = x_s^i - \sum_{j=a}^{b-1} (\tau_{j+1} - \tau_j)\,\pi_\theta(j \mid x_s^i, s, c_{\text{hist}})$$
  - 推理优化：4-NFE 采样时，每个大步 $[s_{k+1}, s_k]$ 覆盖的若干区间输出头权重可静态加权合并为单个线性矩阵 $W_{\text{merged}} = \sum_{j} \frac{\Delta \tau_j}{s_k - s_{k+1}} W_j^\theta$，**推理零额外计算开销**。
- **损失函数（Eq. 4）**：
  $$\mathcal{L}_{\text{LSD}} = \mathbb{E}\left\| \pi_\theta(t \mid x_s^i, s, c_{\text{hist}}) - v^\star\!\left(\operatorname{sg}[\hat{x}_t^i],\; t \mid c_{\text{hist}}\right) \right\|^2$$
- **采样设置**：每次更新对每个 chunk 采样 **$M = 8$ 个源状态**，**最大跳跃距离 0.5**。

#### (B) CD / dCM（Discrete-Time Consistency Distillation, ESD — **优先级 P1**）
- **参数化**：不修改输出头，定义端点映射 $f_\theta(x_s^i, s \mid c_{\text{hist}}) = x_s^i - s\, v_\theta(x_s^i, s \mid c_{\text{hist}})$。
- **损失函数（Eq. 5）**：单步 Teacher Euler 步 $\tilde{x}_t^i = x_s^i - (s - t) v^\star(x_s^i, s \mid c_{\text{hist}})$，
  $$\mathcal{L}_{\text{ESD}} = \mathbb{E}\left\| f_\theta(x_s^i, s \mid c_{\text{hist}}) - \operatorname{sg}\!\left[f_\theta(\tilde{x}_t^i, t \mid c_{\text{hist}})\right] \right\|^2$$
- **Stage 2 源状态构造**：跟随学生自身 4-step 采样器在 $\hat{x}_0^{<i}$ 上的轨迹；令 $s_k$ 为满足 $s_k \ge s$ 的最后一个采样器时间点，将采样器在 $s_k$ 处用于重加噪的 $\hat{x}_0$ 估计以新噪声重新加噪到 $s$ 得到 $x_s^i$。

#### (C) MeanFlow（ESD — **优先级 P2**）
- **参数化**：引入目标时间 $r \le s$ 条件（零初始化额外时间嵌入并注入 Wan2.1 `time_embedding`），预测 $[r, s]$ 平均速度 $u_\theta(x_s^i, r, s \mid c_{\text{hist}})$，流映射 $\Phi_{r \leftarrow s}^\theta(x_s^i \mid c_{\text{hist}}) = x_s^i - (s - r) u_\theta$。
- **损失函数**：目标为 $v^\star(x_s^i, s \mid c_{\text{hist}}) - (s - r)\operatorname{sg}\!\left[\frac{d}{ds} u_\theta\right]$，搭配 MeanFlow 自适应损失权重；其中 $\frac{d}{ds} u_\theta$ **不用 JVP**，改用单步 Teacher Euler 步 $\tilde{x}_t^i$ 上的有限差分近似：
  $$\frac{d}{ds} u_\theta \approx \frac{u_\theta(x_s^i, r, s \mid c_{\text{hist}}) - u_\theta(\tilde{x}_t^i, r, t \mid c_{\text{hist}})}{s - t}$$
- **Stage 2 源状态构造**：因 MeanFlow 4-step 采样器是确定性的，直接从 $s_k$ 处采样器状态做确定性跳跃 $x_s^i = \Phi_{s \leftarrow s_k}^\theta(x_{s_k}^i \mid \hat{x}_0^{<i})$，**不重新加噪**。

#### (D) 全量超参数总表

| 超参数 | $\pi$-Flow (P0) | CD / dCM (P1) | MeanFlow (P2) |
| :--- | :--- | :--- | :--- |
| **骨干与 Teacher** | Wan2.1-T2V-1.3B (Causal 7×3 chunks) | 同左 | 同左 |
| **Timestep Shift / 推理 NFE** | `shift = 6` / 4 NFE (无 CFG) | 同左 | 同左 |
| **Guidance Scales** | $w = 5$；Stage 1 $\gamma=1$；Stage 2 $\gamma=5$ ($i>1$) | 同左 | 同左 |
| **Soft-Skip 层 & 权重参数** | block $\ell = 10$, $\bar{u}=\sigma_u=0.5$ (3×3 pool, 64 bins) | 同左 | 同左 |
| **Batch Size (Causal-rCM / CF)** | **64** / **32** | **64** / **32** | **64** / **32** |
| **Stage 1 Updates** | **64** | **2,000** | **2,000** |
| **Stage 1 LR & Optimizer** | `1e-5` (Adam/AdamW) | `2e-6`, AdamW $\beta=(0, 0.999)$ | `1e-5`, $\beta=(0.9, 0.999)$ |
| **Stage 2 Updates** | **64** | **2,000** | **2,000** |
| **Stage 2 Student LR & $\beta$** | `2e-6`, Adam $\beta=(0, 0.999)$ | `2e-6`, AdamW $\beta=(0, 0.999)$ | `2e-6`, $\beta=(0, 0.999)$ |
| **Drift Model 更新步数 $n$** | **$n = 5$** | **$n = 1$** | **$n = 1$** |
| **Drift Model LR** | `2e-6 / 5 = 4e-7` (Adam) | `2e-6` | `2e-6` |
| **特殊超参** | $K=128$ 区间, $M=8$ 源状态/chunk, max jump $= 0.5$ | Re-noising 4-step source states | Finite-diff $\frac{d}{ds}u_\theta$ + adaptive weight |

---

## 3. 本地硬件评估与工程目录规划

### 3.1 当前机器资源盘点
- **GPU**：8 × NVIDIA H100 80GB HBM3（总显存 640 GB）
- **软件栈**：CUDA 12.9、PyTorch 2.8.0+cu128、`uv` 已就绪（`/mnt/bn/strategy-mllm-train/user/tanyue/uv`）
- **存储**：`/mnt/bn/strategy-mllm-train` 剩余 **9.6 PB**（完全满足 250K 潜变量数据集与大量评测视频存储需求）

### 3.2 Stage 2 显存与并行策略设计
- Stage 2 需同时维护 4 个模型：可训练 Student $\theta$（1.3B）、可训练 Drift Model $v_\psi$（1.3B）、冻结 AR Teacher $v_\phi$（1.3B + ~20M Uncertainty Head）、以及文本编码器 umT5-XXL（~5.7B）。
- **优化策略**：
  1. **离线预计算/CPU 卸载 umT5-XXL**：Stage 1 潜变量数据自带文本嵌入或可一次性缓存；Stage 2 的 `vidprom_filtered_extended.txt` 文本嵌入同样可离线预编码或将 umT5-XXL 置于 CPU offload，彻底省去每卡 ~11 GB 显存占用。
  2. **FSDP（Hybrid/Full Shard）+ Gradient Checkpointing**：在 8×H100 上，两个 1.3B 可训练模型分片后每卡参数 + FP32 优化器状态仅占 ~5–6 GB，冻结 Teacher（BF16）占 ~2.6 GB，单卡剩余 **>70 GB** 用于 KV-Cache 自回归 rollout 与 $M=8$ 批量前向计算。
  3. **Gradient Accumulation**：例如 Causal Forcing（bs=32）用 `micro_bs=1 × 8 GPUs × accum=4`（若显存充裕可 `micro_bs=2 × 8 GPUs × accum=2`）；Causal-rCM（bs=64）用 `micro_bs=2 × 8 GPUs × accum=4`。
  4. **训练时间预估**：$\pi$-Flow 仅需 `64 + 64 = 128` 步更新，在 8×H100 上单次完整两阶段实验预计仅需数小时，非常适合快速闭环迭代和完整消融。

### 3.3 建议项目目录结构
在 `/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap` 下组织如下清晰结构：

```text
/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap/
├── REPRODUCTION_PLAN.md              # 本复现计划文档
├── pyproject.toml / requirements.txt # 依赖锁死（通过 uv 创建独立 .venv）
├── third_party/                      # 只读参考/子模块（Causal-Forcing, DeepForcing 等）
├── assets/
│   ├── wan_models/                   # Wan2.1-T2V-1.3B (VAE, umT5-XXL, config)
│   ├── checkpoints/
│   │   ├── causal_forcing/           # ar_diffusion.pt, causal_forcing.pt
│   │   ├── causal_rcm/               # TF_Diffusion_c3-3.pt, TF-sCM_c3-3.pt, SF-DMD_c3-3_step4.pt
│   │   └── self_forcing/             # self_forcing_dmd.pt
│   ├── datasets/
│   │   ├── causal_forcing_6k/        # 6K 合成干净潜变量（快速调试用）
│   │   └── wan_14b_250k/             # 250K 合成干净潜变量（正式 Stage 1 用）
│   └── prompts/                      # vidprom_filtered_extended.txt, vbench_946.txt, moviegen_128.txt
├── ar_flowmap/
│   ├── models/
│   │   ├── causal_wan.py             # 统一 Causal Wan2.1-1.3B 包装器（支持软跳跃 hook 与 KV-cache）
│   │   ├── ckpt_adapter.py           # Causal-Forcing 与 Causal-rCM 权重键名映射与校验
│   │   ├── piflow_policy.py          # K=128 离散速度头、复制初始化、闭式积分、推理权重静态合并
│   │   ├── meanflow_wrapper.py       # 目标时间 r 零初始化嵌入包装器
│   │   └── uncertainty_head.py       # Frame-local Transformer Uncertainty Head + (mu, sigma) 归一化器
│   ├── guidance/
│   │   ├── motion_aware.py           # Eq.(1) patch-wise soft skip + CFG 负分支组合
│   │   └── anti_drifting.py          # Eq.(2) 在线 Drift Model 维护、n 步更新与负向引导
│   ├── losses/
│   │   ├── piflow_loss.py            # Eq.(4) LSD 损失 + M=8 源状态采样
│   │   ├── cd_loss.py                # Eq.(5) 离散一致性损失 + Stage 2 re-noising source states
│   │   └── meanflow_loss.py          # 有限差分 MeanFlow 损失 + 自适应权重 + deterministic source states
│   ├── trainers/
│   │   ├── train_uncertainty.py      # Stage 0: Uncertainty Head 训练与 64-bin 统计标定
│   │   ├── stage1_tf.py              # Stage 1: Teacher-Forcing 蒸馏（支持 pi-Flow / CD / MeanFlow）
│   │   └── stage2_sf.py              # Stage 2: Self-Forcing 蒸馏 + 在线 Drift Model
│   ├── inference/
│   │   ├── sample_5s.py              # 4-NFE 5s 批量生成 & 32x2 Teacher 推理
│   │   └── sample_30s_deepforcing.py # 集成 Deep Forcing (Deep Sink + Participative Compression) 的 30s 生成
│   └── eval/
│       ├── eval_vbench.py            # 5s VBench (Total/Quality/Semantic/Dynamic)
│       ├── eval_diversity.py         # V-JEPA 2 & VideoMAE V2 pairwise Cos/L2 多样性评测
│       └── eval_vbench_long.py       # 30s 16-clip VBench-Long + ΔIQ / ΔAQ 计算
├── diagnostics/
│   ├── verify_teachers.py            # 校验两个 AR Teacher 权重加载与 32x2 生成质量
│   ├── viz_uncertainty.py            # 复现 Figure 5（帧+不确定度热力图）与 u_p 均值校验 (~0.61)
│   ├── eval_lipschitz_ratio.py       # 复现 Figure 4 & Figure 10 (C_v 与 C_v^local 十分位曲线)
│   └── viz_antidrift_step.py         # 复现 Figure 2(c) 漂移历史下下一步纠偏可视化
├── configs/                          # YAML 实验配置（覆盖全部主实验与消融）
├── scripts/                          # 8×H100 torchrun 启动脚本与自动化评测脚本
└── outputs/                          # 训练 checkpoint、诊断图、生成视频与评测结果 JSON
```

---

## 4. 分阶段复现步骤与里程碑验收

遵循 **“先基线校验 → 再零训练诊断验证核心机理 → 先打通性价比最高的 π-Flow → 再扩展 CD/MeanFlow 与完整消融”** 的推进节奏，每阶段均有量化验收门槛：

### Phase 0：环境配置、资产准备与 Teacher 基线对齐
1. **隔离 Python 环境**：使用 `uv` 在项目内创建 `.venv`（Python 3.10/3.11 + PyTorch 2.8 + `flash-attn` + `transformers`/`diffusers`/`einops`/`lmdb`/`imageio` + `vbench`）。
2. **下载与核验资产**：
   - 下载 `Wan-AI/Wan2.1-T2V-1.3B`（VAE + umT5-XXL）。
   - 下载两个 AR Teacher：`zhuhz22/Causal-Forcing` (`chunkwise/ar_diffusion.pt`) 与 `worstcoder/rcm-Wan` (`Causal_rCM_Wan2.1_T2V_1.3B_480p_TF_Diffusion_c3-3.pt`)。
   - 下载官方对照 checkpoints（`causal_forcing.pt`, `Causal_rCM_*_SF-DMD_c3-3_step4.pt`, `TF-sCM_c3-3.pt`, `self_forcing_dmd.pt`）用于对齐评测脚本。
   - 下载训练数据：先下 `zhuhz22/Causal-Forcing-data`（6K 干净潜变量）用于快速验证，同时准备 `worstcoder/Wan_datasets`（250K 分片）用于完整 Stage 1 训练；下载 `vidprom_filtered_extended.txt` 用于 Stage 2；下载 946 条 VBench 扩展 prompts 与 128 条 Deep Forcing MovieGen prompts。
3. **统一 Causal Wan2.1 加载与校验 (`diagnostics/verify_teachers.py`)**：
   - 实现 `ckpt_adapter.py`，同时兼容 `Causal-Forcing` 与 `Causal-rCM` 的参数命名及时间步编码约定。
   - **验收标准**：
     - 两个 Teacher 以 32 Euler steps + CFG ($w=5$, `shift=6`) 生成的 5 s 视频画质正常、无闪烁/色偏；
     - 在 946 prompts 子集/全集上的 VBench Total 接近论文参考值（Causal Forcing Teacher **~84.46**，Causal-rCM Teacher **~84.38**）；
     - 同步用官方 `causal_forcing.pt` / `Causal-rCM†` 跑通评测脚本，确保 5 s VBench、V-JEPA 2 / VideoMAE V2 多样性、30 s VBench-Long 三个评测管线数值与 Table 1/2 误差在合理统计波动内。

### Phase 1：Uncertainty Head 训练与 Motion-Aware Guidance 零训练诊断
1. **实现 `CausalWanModel` Block-$\ell$ 特征截获与 Soft-Skip Hook**：
   - 在正向分支返回 block $\ell$ 的 detached 中间特征；
   - 在负向分支接受逐 patch 权重 $u \in \mathbb{R}^{B \times N_{\text{chunk}} \times 1}$，按 Eq. (1) 计算 $z = (1-u)\odot z_{\text{no-skip}} + u \odot z_{\text{skip}}$。
2. **训练 Uncertainty Head (`ar_flowmap/trainers/train_uncertainty.py`)**：
   - 实现单层 frame-local Transformer head，在干净潜变量上训练 500 updates（bs=8），使用异方差高斯 NLL 损失。
   - 分别针对 Causal Forcing Teacher 与 Causal-rCM Teacher 各训练一个 head。
3. **64-bin 统计标定与三项零训练诊断**：
   - 预计算 7 chunks × 64 噪声级别的 $(\mu, \sigma)$ 查找表并持久化为 `.pt` 文件。
   - 运行 `diagnostics/viz_uncertainty.py` 与 `diagnostics/eval_lipschitz_ratio.py`。
   - **验收标准**：
     - 裁剪后全集平均跳过权重 $\mathbb{E}[u_p] \approx \mathbf{0.61}$（与附录 C.3 吻合）；
     - Figure 5 可视化中，高不确定度（红色）清晰聚焦在运动前景物体上，静态背景接近 0；
     - Figure 4 诊断曲线在 Chunk 2 上复现论文趋势：**CFG 基本无法降低 $C_v$，Uniform SLG 中等降低，Motion-Aware Guidance 降幅最大**；
     - Figure 10 诊断曲线在最高不确定度十分位 $D_{10}$ 上，$1/C_v^{\text{local}}$ 相对 CFG 提升显著高于 Uniform SLG（同时借此最终确认 block $\ell=10$ 是 0-indexed `blocks[10]` 还是 1-indexed `blocks[9]`）。

### Phase 2：核心主力方法 —— $\pi$-Flow 两阶段蒸馏（P0）
1. **实现 $K=128$ 离散速度策略 (`ar_flowmap/models/piflow_policy.py`)**：
   - 构建 shift=6 的 128 区间网格 $0 = \tau_0 < \dots < \tau_{128} = 1$；
   - 将 Wan2.1 输出头扩展为 128 个并行头并复制 Teacher 权重初始化；
   - 实现闭式区间积分 $\Phi_{t\leftarrow s}^\theta$ 与推理期 4-NFE 静态权重合并。
2. **Stage 1：Teacher-Forcing 蒸馏（64 updates）**：
   - 每 chunk 采样 $M=8$ 源状态、最大跳跃 0.5；`lr=1e-5`，bs=32（Causal Forcing）/ 64（Causal-rCM），$w=5, \gamma=1$。
   - 在 Causal Forcing 上先行运行 Stage 1 小消融对比（CFG-only vs fixed $u=0.5/0.61/1.0$ vs Motion-Aware Guidance）。
   - **Stage 1 验收标准**：Causal Forcing Stage 1 $\pi$-Flow 的 5 s VBench 达到 **~84.01**，且严格优于 CFG-only (~83.66) 和所有固定 $u$ 方案（对齐 Table 5 & Table 7）。
3. **实现在线 Drift Model 与 Anti-Drifting Guidance (`ar_flowmap/guidance/anti_drifting.py`)**：
   - 构建 $v_\psi$（从 $v_\phi$ 初始化）及 $n=5$ 步在线更新逻辑（1 步复用当前 rollout + 4 步更新后学生无梯度新 rollout，仅 $i>1$）。
   - 运行 `diagnostics/viz_antidrift_step.py`：在明显漂移的 Stage 1 rollout 历史上验证 $v_\phi + 4(v_\phi - v_\psi)$ 能够肉眼可见地修复下一 chunk 的画质漂移（复现 Figure 2c）。
4. **Stage 2：Self-Forcing 蒸馏（64 updates）**：
   - 从 Stage 1 checkpoint 初始化 Student，在 `vidprom_filtered_extended.txt` 上跑 64 updates（Student `lr=2e-6`, Adam $\beta=(0,0.999)$; Drift `lr=4e-7`, $n=5$; $w=5, \gamma=5$ on $i>1$）。
   - 分别完成 **Causal Forcing** 与 **Causal-rCM** 两个 base 的完整 $\pi$-Flow 蒸馏。
   - **Stage 2 验收标准**：
     - Causal Forcing $\pi$-Flow：5 s VBench Total **~84.76** (Quality **~85.83**, Dynamic **~88.3**)，V-JEPA 2 Cos **~0.0964**（显著高于 Causal Forcing DMD 的 0.0745）；
     - Causal-rCM $\pi$-Flow：5 s VBench Total **~84.87** (Quality **~85.76**)，V-JEPA 2 Cos **~0.0735**，30 s $\Delta\text{IQ}$ **~-1.64**（较无抗漂移 -3.88 减半以上）。

### Phase 3：完整多维度评测体系落地
1. **5 s VBench 全量评测 (`eval_vbench.py`)**：946 extended prompts × 5 seeds (0–4) = 4,730 条视频，汇总 Total / Quality / Semantic / Dynamic。
2. **样本多样性评测 (`eval_diversity.py`)**：复用上述同批 4,730 条视频，提取冻结 V-JEPA 2 与 VideoMAE V2 特征，计算每个 prompt 下 $\binom{5}{2}=10$ 对视频的平均 cosine 距离 ($1-\cos$) 与 L2 距离。
3. **30 s 长视频漂移评测 (`sample_30s_deepforcing.py` & `eval_vbench_long.py`)**：
   - 接入 Deep Forcing 的 Deep Sink + Participative Compression KV-Cache 策略；
   - 在 128 MovieGen prompts × 5 seeds 上生成 30 s 视频，每条切分为 16 个 ~2 s clips；
   - 计算 VBench-Long 全 7 维度指标 + $\Delta\text{IQ}, \Delta\text{AQ}$（后 3 clips 均值减去前 3 clips 均值）。

### Phase 4：扩展至 CD (dCM) 与 MeanFlow 目标（P1 / P2）
在已验证无误的两套 Guidance 模块之上，直接插入另外两个 FlowMap 目标，验证方法的通用性：
1. **Discrete CD (`cd_loss.py`)**：Stage 1 (2,000 steps) + Stage 2 (2,000 steps, $n=1$, re-noising 4-step sampler source states)，复现 Causal-rCM (~84.54) 与 Causal Forcing (~83.70) 两组结果。
2. **Finite-Difference MeanFlow (`meanflow_loss.py`)**：为 Wan2.1 增加零初始化目标时间 $r$ 条件嵌入，实现单步 Teacher Euler 有限差分 + 自适应加权 + Stage 2 确定性跳跃 source states；Stage 1 (2,000 steps) + Stage 2 (2,000 steps, $n=1$)，复现 Causal-rCM (~84.66) 与 Causal Forcing (~84.20) 两组结果。

### Phase 5：核心消融实验复现（Tables 3–9）
在 Causal Forcing（主消融）与 Causal-rCM（补充消融）上系统复现关键对照实验：
- **Table 6（双模块贡献消融，Causal Forcing $\pi$-Flow）**：Ours (84.76) vs `-anti-drifting` (84.35) vs `-motion-aware` (84.19) vs `-both / CFG only` (81.61)。
- **Table 3 & 8（Drift Model 更新频次 $n$ 对多样性的影响）**：$n=5, \gamma=5$ vs $n=1, \gamma=5$ vs $\gamma=1$。
- **Table 4 & 9（Anti-Drifting 对 30 s 漂移的影响）**：验证 $\Delta\text{IQ}, \Delta\text{AQ}$ 和 DD 在启用抗漂移后同步改善。

---

## 5. 论文未明写的关键实现细节与风险预案

以下 7 处细节在论文中较为简略，必须在编码与 Phase 1–2 早期通过小实验明确锁定，避免隐藏 Bug：

1. **Block $\ell = 10$ 的索引约定（0-indexed vs 1-indexed）**
   - Wan2.1-1.3B 共 30 个 Transformer Block（`blocks[0..29]`）。PDD 论文在 Wan2.1-1.3B 同样跳过 layer 10。
   - **确认手段**：在 Phase 1 的 `eval_lipschitz_ratio.py` 中分别测试 `blocks[9]` 与 `blocks[10]`，对比 Chunk 2 的 $C_v(\lambda)$ 下降幅度与 $u_p$ 均值（0.61），直接选定匹配论文曲线的索引。

2. **$\pi$-Flow 中“$M=8$ 源状态”与“最大跳跃 0.5”的精确定义**
   - 论文给出 $K=128$ 固定区间、每 chunk 采样 $M=8$ 个源状态、最大跳跃 $0.5$，但未展开采样网格细节：
     - **跳跃 0.5 的空间**：在 PDD [33] 中，$N=128$ 时 $L_{\max}=64$ 个区间（即 unwarped 时间网格空间跳跃 $0.5$，保证 2-NFE/4-NFE 采样覆盖，4-NFE 每步跨 32 区间）；另一种可能是 warped $\sigma$ 空间 $|s-t| \le 0.5$。
     - **Teacher 监督单步目标**：Eq. (4) 写为单点评估 $v^\star(\operatorname{sg}[\hat{x}_t^i], t \mid x_0^{<i})$（Euler 形式），需确认评估点 $t$ 是目标区间上界 $\tau_{j+1}$ 还是中点 $\tau_{j+1/2}$。
     - **Stage 2 源状态来源**：8 个源状态是在 4-step rollout 轨迹的 4 个节点及中间插值状态上采样，还是在学生 rollout 干净帧 $\hat{x}_0^i$ 上加噪 / 沿学生轨迹滚动产生。
   - **确认手段**：因为 $\pi$-Flow Stage 1 仅 64 updates（8×H100 上极快），在 Phase 2 初期用受控对比实验对照 Table 7（Stage 1 84.01 vs CFG 83.66）即可迅速锁定最优实现。

3. **Teacher-Forcing 并行度与 KV-Cache 一致性**
   - Stage 1 既可以采用 Causal-rCM 式的 packed block-causal attention 一次前向处理全部 7 chunks（带 clean context 拼接），也可以逐 chunk 构建干净历史 KV-Cache；必须严格保证 Stage 1 与 Stage 2/推理的 RoPE 位置编码、因果注意力掩码完全一致，避免 train-test mismatch。
   - Stage 2 必须使用因果 KV-Cache 逐 chunk 自回归生成（与 Self Forcing / Causal Forcing 一致），注意 clean history 写入 KV-Cache 时使用 `timestep = 0`（确认 `context_noise = 0`）。

4. **两个 AR Teacher 的接口与约定差异**
   - `Causal-Forcing` (`chunkwise/ar_diffusion.pt`) 基于 Self-Forcing 的 `CausalWanModel`（中文 negative prompt、timestep 范围 `[0, 1000]`）；
   - `Causal-rCM` (`Causal_rCM_Wan2.1_T2V_1.3B_480p_TF_Diffusion_c3-3.pt`) 基于 `NVlabs/rcm` 的 `wan2pt1.py`（使用 `umT5_wan_negative_emb.pt`、`sigma_max=1600` 缩放约定）。
   - **预案**：Phase 0 必须先对两个 Teacher 分别做数值一致性校验（用原生配置生成 32×2 视频并与论文 Table 1 的 84.46 / 84.38 对齐），再进入蒸馏阶段。

5. **混合精度稳定性（BF16 vs FP32）**
   - `Causal-Forcing` 官方 README 明确提示 CD/DMD 在纯 BF16 下可能出现画面模糊或坍缩。
   - **预案**：默认主干前向采用 BF16，但所有优化器主权重、FlowMap 损失、$\pi$-Flow 区间积分累加、Uncertainty Head 指数项（`exp(-u_hat)` 做合理 clamp 如 `[-10, 10]`）及归一化统计均强制使用 FP32；若 CD/MeanFlow 仍有发糊迹象，可切换全 FP32 对照验证。

6. **Uncertainty Head 具体结构与优化细节**
   - 论文指定“single frame-local Transformer layer on detached features of block $\ell=10$”，未详述是否含 timestep AdaLN、学习率及优化器。
   - **预案**：采用与 Wan2.1 相同隐藏维度的单层帧内 Transformer Block（可选带时间步调制，因为不同噪声水平 $t$ 下的残差分布差异大，传入 `t_emb` 更有利于拟合 Proposition 1(ii) 中的 $\frac{1}{t^2}\operatorname{tr}\Sigma_t$），用 AdamW `lr=1e-4` 训练 500 步，直接通过 Figure 5 热力图与 Figure 10 十分位增益验证效果。

7. **评测协议完全对齐（V-JEPA 2 / VideoMAE V2 与 VBench-Long）**
   - 论文直接沿用 PDD [33] 的多样性评测协议（V-JEPA 2 & VideoMAE V2）与 Deep Forcing [44] 的 30 s 评测协议。
   - **预案**：在 Phase 0 即下载官方公开的 `self_forcing_dmd.pt`、`causal_forcing.pt` 与 `Causal-rCM†` 权重，先跑一遍我们的评测脚本并核对 Table 1 & Table 2 对应行数值；只有当评测脚本复现官方 checkpoint 的数值误差极小时，才认为评测管线过关。

---

## 6. 目标复现验收指标对照表

### 6.1 5 秒视频生成质量与多样性（对照论文 Table 1, 4-NFE）

| AR Base | 方法 | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | V-JEPA 2 Cos ↑ | V-JEPA 2 L2 ↑ | VideoMAE V2 Cos ↑ | VideoMAE V2 L2 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Causal-rCM** | AR Teacher (32×2) | 84.38 | 84.85 | 82.47 | 65.0 | 0.0624 | 23.2 | 0.0128 | 2.60 |
| **Causal-rCM** | Causal-rCM DMD† (14B) | 84.92 | 85.44 | 82.82 | 81.1 | 0.0666 | 23.6 | 0.0166 | 2.95 |
| **Causal-rCM** | **Ours ($\pi$-Flow)** | **84.87** | **85.76** | **81.29** | **71.4** | **0.0735** | **25.2** | **0.0143** | **2.77** |
| **Causal-rCM** | **Ours (MeanFlow)** | 84.66 | 85.19 | 82.55 | 65.8 | 0.0656 | 23.7 | 0.0126 | 2.58 |
| **Causal-rCM** | **Ours (CD)** | 84.54 | 85.20 | 81.91 | 68.3 | 0.0634 | 23.4 | 0.0122 | 2.56 |
| **Causal Forcing** | AR Teacher (32×2) | 84.46 | 85.11 | 81.86 | 77.8 | 0.0882 | 26.9 | 0.0236 | 3.50 |
| **Causal Forcing** | Causal Forcing DMD† (14B) | 84.74 | 85.41 | 82.02 | 83.9 | 0.0745 | 24.4 | 0.0198 | 3.24 |
| **Causal Forcing** | **Ours ($\pi$-Flow)** | **84.76** | **85.83** | **80.46** | **88.3** | **0.0964** | **27.8** | **0.0281** | **3.81** |
| **Causal Forcing** | **Ours (MeanFlow)** | 84.20 | 84.80 | 81.80 | 69.7 | 0.0842 | 26.3 | 0.0216 | 3.32 |
| **Causal Forcing** | **Ours (CD)** | 83.70 | 84.55 | 80.32 | 69.7 | 0.0875 | 26.6 | 0.0241 | 3.54 |

### 6.2 30 秒长视频质量与漂移（对照论文 Table 2 & 4 & 9）

| AR Base | 方法 | DD ↑ | AQ ↑ | IQ ↑ | $\Delta\text{IQ}$ ↑ (越近0越好) | $\Delta\text{AQ}$ ↑ (越近0越好) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Causal-rCM** | Causal-rCM DMD† | 65.6 | 61.41 | 65.92 | −3.28 | −4.06 |
| **Causal-rCM** | **Ours ($\pi$-Flow)** | **41.1** | **62.13** | **67.41** | **−1.64** | **−3.83** |
| **Causal-rCM** | Ours ($\pi$-Flow) `-anti-drifting` | 42.0 | — | — | −3.88 | −6.41 |
| **Causal-rCM** | Ours (MeanFlow) / Ours (CD) | 41.7 / 41.3 | 61.81 / 60.27 | 67.19 / 68.25 | −1.95 / −1.97 | −4.12 / −4.01 |
| **Causal Forcing** | Causal Forcing DMD† | 81.7 | 58.71 | 68.92 | −1.44 | −5.59 |
| **Causal Forcing** | **Ours ($\pi$-Flow)** | **82.1** | **57.92** | **64.62** | **−4.94** | **−6.80** |
| **Causal Forcing** | Ours ($\pi$-Flow) `-anti-drifting` | 62.7 | — | — | −7.79 | −9.49 |

### 6.3 核心消融验证目标（Causal Forcing $\pi$-Flow, 对照论文 Table 5 & 6）
- **Stage 1**：Motion-Aware (**84.01**) > Fixed $u=0.61$ (83.69) ≈ CFG-only (83.66) > Fixed $u=0.5$ (83.54) > Fixed $u=1.0$ (83.43)。
- **Stage 2**：Ours (**84.76**) > `-anti-drifting` (84.35) > `-motion-aware` (84.19) >> `-both / CFG only` (81.61)。

---

## 7. 参考链接汇总

- **本文项目主页**：[ar-video-flowmap Project Page](https://enkeejunior1.github.io/ar-video-flowmap/)
- **本文 arXiv 论文**：[arXiv:2611.31164v1](https://arxiv.org/abs/2611.31164) / [HTML 全文](https://arxiv.org/html/2611.31164v1)
- **本文静态主页仓库**：[enkeejunior1/ar-video-flowmap](https://github.com/enkeejunior1/ar-video-flowmap)
- **一作早期原型仓库**：[enkeejunior1/self-forcing](https://github.com/enkeejunior1/self-forcing)
- **Causal Forcing 代码与权重**：[thu-ml/Causal-Forcing](https://github.com/thu-ml/Causal-Forcing) · [zhuhz22/Causal-Forcing](https://huggingface.co/zhuhz22/Causal-Forcing) · [zhuhz22/Causal-Forcing-data](https://huggingface.co/datasets/zhuhz22/Causal-Forcing-data)
- **Causal-rCM 代码与权重**：[NVlabs/rcm](https://github.com/NVlabs/rcm) · [worstcoder/rcm-Wan](https://huggingface.co/worstcoder/rcm-Wan) · [worstcoder/Wan_datasets](https://huggingface.co/datasets/worstcoder/Wan_datasets)
- **Self Forcing 代码与提示词**：[guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing) · [gdhe17/Self-Forcing](https://huggingface.co/gdhe17/Self-Forcing)
- **Deep Forcing（30 s 评测 KV-Cache）**：[cvlab-kaist/DeepForcing](https://github.com/cvlab-kaist/DeepForcing)
- **Parallel Decoding Distillation（$K=128$ 离散策略与多样性协议参考）**：[arXiv:2607.26004v1](https://arxiv.org/abs/2607.26004)
- **Wan2.1 基础模型**：[Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
