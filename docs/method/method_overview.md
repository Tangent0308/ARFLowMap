# AR Video FlowMap Distillation — 方法原理精讲

> **对应论文**：*Analyzing and Improving FlowMap Distillation of Autoregressive Video Models*（Yong-Hyun Park et al., [arXiv:2611.31164v1](https://arxiv.org/abs/2611.31164)）  
> **配套文档**：完整复现路线与 CD/MeanFlow 超参见 [`reproduction_plan.md`](reproduction_plan.md)；逐文件源码映射见 [`../implementation/architecture_mapping.md`](../implementation/architecture_mapping.md)。

---

## 1. 研究目标与问题设定

传统少步自回归视频模型（如 Self Forcing、Causal Forcing）依赖 **DMD（Distribution Matching Distillation）+ 14B 双向大教师** 才能获得高画质，但这既要求维护昂贵的双向大教师与在线 Score 网络，又因为逆 KL 的 mode-seeking 特性显著拉低生成样本的多样性。

本文（AR Video FlowMap）探索：**完全不依赖 DMD 和 14B 双向教师，能否仅靠一个 1.3B 分块因果 AR 扩散教师 $v_\phi$ 和纯轨迹忠实（trajectory-faithful）的 FlowMap 蒸馏，训练出 4-NFE（推理无 CFG）的高画质、高多样性因果视频生成器？**

### 视频潜空间与分块自回归约定
- **潜变量表示**：Wan2.1-T2V-1.3B（480p，$832 \times 480$，81 像素帧 = 5 秒，16 FPS）经 3D VAE 编码为 21 个潜帧，统一张量布局为 `[B, 21, 16, 60, 104]`，按时间均匀划分为 **$L = 7$ 个 chunk**（每 chunk 3 潜帧，$x_0 = (x_0^1, \dots, x_0^7)$）。
- **线性 Rectified Flow**：对每个 chunk $i$，给定因果历史 $c_{\text{hist}} \in \{x_0^{<i}, \hat{x}_0^{<i}\}$ 与偏移噪声水平 $t \in [0, 1]$（`0=干净, 1=纯噪`，时间偏移 $\sigma(u) = \frac{6u}{1 + 5u}$）：
  $$x_t^i = (1 - t) x_0^i + t x_1^i, \qquad x_1^i \sim \mathcal{N}(0, I), \qquad v_{\text{target}} = x_1^i - x_0^i.$$
- **FlowMap 定义**：从较噪时刻 $s$ 积分到较干净时刻 $t$（$0 \le t < s \le 1$）：
  $$\Phi_{t \leftarrow s}(x_s^i \mid c_{\text{hist}}) = x_s^i - \int_t^s v^\star(x_\tau^i, \tau \mid c_{\text{hist}})\,\mathrm{d}\tau.$$

---

## 2. 直接做 AR FlowMap 蒸馏为何失败？（两大根因）

直接把标准 FlowMap 蒸馏（$\pi$-Flow / CD / MeanFlow）套在 AR 教师上，画质会严重落后（纯 CFG 基线 VBench 仅 `81.61`）。论文定位出两个正交的失败根因：

1. **根因一：自回归滚动漂移（Rollout Drift）**
   - Stage 1（Teacher-Forcing）仅见过真实干净历史 $x_0^{<i}$，推理时暴露偏差逐 chunk 累积；
   - 进入 Stage 2（Self-Forcing）喂入学生自生成历史 $\hat{x}_0^{<i}$ 后，由于 AR 教师 $v_\phi(x_t^i, t \mid \hat{x}_0^{<i})$ 本身只在干净历史上训过，看到已经退化的历史只会**顺着退化趋势继续预测**，无法像 SF-DMD 的双向教师那样从全局序列拉偏纠错。
2. **根因二：运动区域的高复杂度速度场（Proposition 1）**
   - 论文证明，条件后验协方差 $\Sigma_t = \operatorname{Cov}(x_0 \mid x_t)$ 越大，速度场 Jacobian 范数下界越高，且流匹配均方残差直接刻画该不确定度：
     $$\|\nabla_{x_t} v\|_{\text{op}} \ge \frac{1 - t}{t^3}\|\Sigma_t\|_{\text{op}} - \frac{1}{t}, \qquad \mathbb{E}\bigl[\|v_\phi(x_t^i, t \mid x_0^{<i}) - (x_1^i - x_0^i)\|^2 \mid x_t^i\bigr] = \frac{1}{t^2}\operatorname{tr}\Sigma_t.$$
   - 从第 2 个 chunk 开始，静态背景已被前序历史锁死，不确定度高度集中在**运动前景 patch**；但文本提示几乎不包含帧间细粒度运动信息，导致标准 CFG 在第 2 chunk 之后**无法平滑速度场**，少步学生拟合该高曲率速度场时必然产生运动模糊与畸变。

---

## 3. 两大核心机制与统一引导公式

两项改进**只修改教师速度场 $v^\star$**，不改动学生主干，可即插即用接入 $\pi$-Flow / CD / MeanFlow：

### 3.1 Motion-Aware Guidance（解决运动高曲率速度场，Stage 1 & 2 全程开启）
1. **Stage 0 预训练 Uncertainty Head**：在冻结条件教师 block $\ell = 10$（0-indexed）的 detached 特征上挂接单层 **frame-local Transformer**（带噪声水平 $\sigma$ 的 AdaLN 调制），对每帧 $30 \times 52 = 1560$ 个 patch 预测对数不确定度 $\hat{u}_p$，以异方差高斯 NLL 训练（仅需 300–500 步，~16 分钟）：
   $$\mathcal{L}_{\text{unc}} = \frac{1}{2}\Bigl(e_p \exp(-\hat{u}_p) + \hat{u}_p\Bigr), \qquad e_p = \operatorname{mean}_{\text{patch}}\bigl\|v_\phi - (x_1 - x_0)\bigr\|^2.$$
2. **$3 \times 3$ 空间平滑与 64-bin 归一化**：对 $\hat{u}_p$ 做 $3 \times 3$ 均值池化（必须 `count_include_pad=False`）得 $\tilde{u}_p$，在预标定的 $7 \text{ chunks} \times 64 \text{ noise bins}$ 表上插值 $(\mu, \sigma)$，算逐 patch 软跳跃权重（**仅在 0 下截断，不在 1 上截断**，实测全局均值 $\approx 0.61$）：
   $$u_p = \max\!\left(0,\; \bar{u} + \sigma_u \frac{\tilde{u}_p - \mu(i, t)}{\sigma(i, t)}\right), \qquad \bar{u} = \sigma_u = 0.5.$$
3. **Patch-wise Soft Skip（Eq. 1）**：评估 CFG 负分支 $v_\phi^-$ 时，在 block $\ell = 10$ 按正向分支算出的 $u_p$ 混合输入特征 $z_{\text{skip}}$ 与输出特征 $z_{\text{no-skip}}$：
   $$z = z_{\text{no-skip}} + u \odot \bigl(z_{\text{skip}} - z_{\text{no-skip}}\bigr).$$
   静态背景 $u_p \approx 0$ 退化为标准 CFG，高不确定度运动前景 $u_p > 0$ 自动获得更强的 Skip-Layer 平滑。

### 3.2 Anti-Drifting Guidance（解决自回归滚动漂移，Stage 2 且 $i > 1$ 开启）
- 在 Stage 2 开始时，从冻结 AR 教师初始化一个**在线漂移模型 $v_\psi \leftarrow v_\phi$**；
- 在学生自生成 rollout 的**非首块（$i > 1$）**上以标准流匹配损失持续在线训练 $v_\psi$（每更新 1 步学生，紧跟 $n = 5$ 步漂移模型更新，第 1 步复用学生刚用过的 rollout，后 $n-1$ 步用更新后学生重新采样）：
  $$\mathcal{L}_\psi = \mathbb{E}\Bigl\|v_\psi\!\bigl((1-t)\hat{x}_0^i + t x_1^i,\; t \mid \hat{x}_0^{<i}\bigr) - \bigl(x_1^i - \hat{x}_0^i\bigr)\Bigr\|^2 \qquad (i > 1).$$
- 把 $v_\psi$ 当作负向引导分支（$\gamma = 5$），将教师目标推向远离学生漂移的方向。

### 3.3 统一目标速度公式（Eq. 2）
$$v^\star(x_t^i, t \mid c_{\text{hist}}) = v_\phi + (w - 1)\bigl(v_\phi - v_\phi^-\bigr) + (\gamma - 1)\bigl(v_\phi - v_\psi\bigr).$$
- **Stage 1（Teacher-Forcing）**：$c_{\text{hist}} = x_0^{<i}$，$w = 5$，$\gamma = 1$（仅开 Motion-Aware）；
- **Stage 2（Self-Forcing）**：$c_{\text{hist}} = \hat{x}_0^{<i}$，$w = 5$；chunk $i=1$ 时 $\gamma=1$，chunk $i>1$ 时 $\gamma=5$（双引导齐开）。

---

## 4. 本仓库当前主线蒸馏目标：$\pi$-Flow（$K=128$ 离散速度策略）

```text
三阶段完整数据流（Fast-Track P0：Causal Forcing 1.3B + π-Flow K=128）：

  [Stage 0] 干净 Wan-14B 潜变量 (10 shards)
     └─► 冻结 AR Teacher block 10 特征 ─► 训 UncertaintyHead (300步) + 64-bin 标定 ─► uncertainty_head.pt

  [Stage 1] 干净 Wan-14B 潜变量 + uncertainty_head.pt
     └─► 扩展学生输出头 1→128 份（复制初始化），Teacher-Forcing (w=5, γ=1, 64 updates) ─► stage1_final.pt

  [Stage 2] 24.8万 VidProM Prompts + stage1_final.pt + uncertainty_head.pt + 在线 Drift Model v_ψ
     └─► Phase A: 学生 4-NFE 自回归 rollout 抽 M=8 源状态 ─► 双引导 (w=5, γ=5) 更新 Student 1 步
     └─► Phase B: 1 步复用 + 4 步新鲜 rollout ─► 流匹配更新 Drift Model v_ψ 共 n=5 步
     └─► 循环 64 轮 ─► stage2_final.pt（推理丢弃 Teacher / UncertaintyHead / Drift，纯 4-NFE 无 CFG！）
```

- **策略头参数化**：保留 30 层 Wan2.1 主干，仅把最终线性头（`1536 → 64`）复制扩展为 $K=128$ 个区间头（对应 `shift=6` 网格 $0 = \tau_0 < \dots < \tau_{128} = 1$）。
- **单矩阵融合闭式积分**：从源点 $s = \tau_b$ 跳到目标点 $t$ 时，利用线性分配律将跨过区间的线性头权重按 $\Delta\tau_j$ 预先融合为单个 `[B, 64, 1536]` 矩阵再做 1 次 `bmm`，显存和计算量比展开 128 份降低 **128×**。
- **LSD 模仿损失（Eq. 4）**：每 chunk 取 $M=8$ 个源状态（`[128, 112, ..., 16]`，Stage 2 中复用 4-NFE 前向零额外 NFE 抽出），最大跳跃距离 `64` 格（0.5），在中点 $t_{\text{mid}}$ 查询脱梯度的引导教师 $v^\star$：
  $$\mathcal{L}_{\text{LSD}} = \mathbb{E}\Bigl\|\pi_\theta(j \mid x_s^i, s, c_{\text{hist}}) - v^\star\!\bigl(\operatorname{sg}[\hat{x}_{t_{\text{mid}}}^i],\; t_{\text{mid}} \mid c_{\text{hist}}\bigr)\Bigr\|^2.$$
- **极高训练效率**：Stage 1（64 步）+ Stage 2（64 步）总计仅 **128 次学生更新**（vs CD/MeanFlow 需要 `2000 + 2000 = 4000` 步），单机 8×H100 约 **15.3 小时**即可跑完三阶段全流程。

---

## 5. 第二蒸馏目标：Finite-Difference MeanFlow（ESD，本仓库已完整实现）

除 $\pi$-Flow（LSD）外，论文（Appendix C.2 & C.5）同样将相同的双引导公式 $v^\star$ 接入 **MeanFlow（Eulerian Self-Distillation, ESD）**，代码已完整落地在 [`ar_flowmap/models/meanflow_policy.py`](../../ar_flowmap/models/meanflow_policy.py)、[`ar_flowmap/losses/meanflow_loss.py`](../../ar_flowmap/losses/meanflow_loss.py) 及 Stage 1/2 训练器中：

- **双时间参数化**：不修改输出头，在 Wan2.1 的 `time_embedding` 输出之后、`time_projection` 与 `head` 之前叠加一个**末层全零初始化**的目标时间 MLP `TargetTimeEmbedding`（默认嵌入区间宽度 $(s - r)\times 1000$，仅增 ~2.76M 参数），预测平均速度 $u_\theta(x_s^i, r, s \mid c_{\text{hist}})$，保证第 0 步与预训练 AR 教师逐位恒等：
  $$\Phi^\theta_{r \leftarrow s}(x_s^i \mid c_{\text{hist}}) = x_s^i - (s - r)\, u_\theta(x_s^i, r, s \mid c_{\text{hist}}).$$
- **免 JVP 有限差分目标 + 自适应加权**：沿引导教师 $v^\star(x_s^i, s \mid c_{\text{hist}})$ 走单步 Euler 步 $\tilde{x}_t^i = x_s^i - (s - t)\,v^\star$（对应 32 步教师网格 $\Delta u = 1/32$，$r \le t < s$），用有限差分近似全导数 $\frac{\mathrm{d}}{\mathrm{d}s}u_\theta$，规避视频 DiT 上的昂贵二阶/JVP 开销，并对每个样本施加 MeanFlow 自适应权重 $w = (\operatorname{sg}[\|\Delta\|^2] + c)^{-p}$（$p=1.0, c=10^{-3}$）：
  $$u_{\text{target}} = v^\star(x_s^i, s \mid c_{\text{hist}}) - (s - r)\,\operatorname{sg}\!\left[\frac{u_\theta(x_s^i, r, s \mid c_{\text{hist}}) - u_\theta(\tilde{x}_t^i, r, t \mid c_{\text{hist}})}{s - t}\right].$$
- **Stage 2 确定性跳跃源状态（无重加噪）与 $n=1$ 漂移更新**：记学生 4-NFE 确定性采样网格为 $s_0 = 1 > s_1 > s_2 > s_3 > 0$（`shift = 6`），对采样源时刻 $s$ 取最后一个满足 $s_k \ge s$ 的节点做一次确定性跳跃 $x_s^i = \Phi^\theta_{s \leftarrow s_k}(x_{s_k}^i \mid \hat{x}_0^{<i})$；每步学生更新（`2,000` 步，`lr = 2e-6`, $\beta=(0, 0.999)$）后仅复用该批 rollout 更新 Drift Model $n = 1$ 步（`lr = 2e-6`）。

