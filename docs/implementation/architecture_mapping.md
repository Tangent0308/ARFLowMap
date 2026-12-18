# AR Video FlowMap Distillation — 论文方法与代码实现对照手册

> **对应论文**：*Analyzing and Improving FlowMap Distillation of Autoregressive Video Models*（Yong-Hyun Park et al., [arXiv:2611.31164v1](https://arxiv.org/abs/2611.31164)）  
> **代码根目录**：`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap`  
> **主配置**：`configs/p0_causal_forcing_piflow.yaml`

本文档按**“论文方法定义 ↔ 本仓库代码实现”**逐模块对照编写，帮助读者在不翻阅全部源码的前提下，清楚理解论文每个公式、模块在代码中的精确位置（文件与行号）、张量形状、数据流以及多卡训练工程细节。

---

## 1. 代码目录结构与论文组件总映射

```text
ARVideoFlowMap/
├── configs/
│   ├── p0_causal_forcing_piflow.yaml          # Causal Forcing 1.3B + π-Flow 完整超参配置
│   └── p2_causal_forcing_meanflow.yaml        # Causal Forcing 1.3B + Finite-Difference MeanFlow 超参配置
├── ar_flowmap/
│   ├── utils/
│   │   ├── sdpa_patch.py                      # Hopper cuDNN FA3 注意力替换 + shift=6 时间网格工具
│   │   └── data.py                            # Wan_datasets tar 分片加载器、Prompt 加载、umT5 / VAE 封装
│   ├── models/
│   │   ├── causal_wan_hooks.py                # CausalWanModel 封装：只读广播 KV-Cache、Packed-TF、block-l 特征截获、软跳跃与可选额外时间嵌入
│   │   ├── uncertainty_head.py                # 单层 frame-local Transformer 不确定度头 + 64-bin 线性插值归一化器
│   │   ├── piflow_policy.py                   # K=128 离散速度头、复制初始化、单矩阵融合闭式积分、4-NFE 采样器
│   │   └── meanflow_policy.py                 # 零初始化目标时间嵌入 TargetTimeEmbedding + MeanFlowStudent 4-NFE 确定性采样器
│   ├── guidance/
│   │   └── guided_teacher.py                  # Eq.(1) Motion-Aware + Eq.(2) Anti-Drifting 统一引导教师
│   ├── losses/
│   │   ├── piflow_loss.py                     # Eq.(4) π-Flow LSD 损失 + 附录 C.4 在线 Drift Model 流匹配损失
│   │   └── meanflow_loss.py                   # 附录 C.2/C.5 有限差分 MeanFlow ESD 损失 + 自适应加权 + Stage 2 确定性跳跃源状态
│   ├── trainers/
│   │   ├── train_uncertainty.py               # Stage 0：Uncertainty Head 训练 + 64-bin 标定 + Fig.4/5 诊断
│   │   ├── stage1_piflow.py                   # Stage 1：Teacher-Forcing π-Flow 8 卡分布式训练（64 updates）
│   │   ├── stage2_piflow.py                   # Stage 2：Self-Forcing π-Flow + 在线 Drift Model 8 卡训练（64 updates）
│   │   ├── stage1_meanflow.py                 # Stage 1：Teacher-Forcing MeanFlow 8 卡分布式训练（2,000 updates）
│   │   └── stage2_meanflow.py                 # Stage 2：Self-Forcing MeanFlow + 在线 Drift Model (n=1) 8 卡训练（2,000 updates）
│   ├── inference/
│   │   ├── sample_piflow.py                   # 5s 分布式采样（支持 π-Flow / MeanFlow / 官方 DMD / 32×2 Teacher）
│   │   └── sample_30s_deepforcing.py          # 30s Deep Forcing 分布式采样（支持 π-Flow / MeanFlow / DMD）
│   └── eval/
│       ├── eval_vbench.py                     # 官方 5s VBench 与 30s 16-clip VBench-Long (ΔIQ / ΔAQ)
│       ├── eval_vbench_parallel.py            # 8 卡并行跑全部 16 维度官方 VBench 并聚合总分
│       ├── eval_diversity.py                  # V-JEPA 2 / VideoMAE 跨 5-seed 成对余弦/L2 多样性评测
│       └── compare_side_by_side.py            # 5s / 30s 关键帧拼图工具
├── tests/
│   └── test_meanflow_smoke.py                 # MeanFlow 合成 ODE 收敛、第 0 步恒等性、梯度与 Stage 2 跳跃单测
└── scripts/
    ├── run_p0_all.sh                          # π-Flow 端到端一键复现脚本
    └── run_meanflow_all.sh                    # MeanFlow 端到端一键复现脚本
```

### 论文核心组件 ↔ 代码位置速查表

| 论文章节 / 公式 | 论文核心概念 | 对应代码文件与核心符号 |
| :--- | :--- | :--- |
| Sec. 3, 5.1 | 分块因果流匹配（7×3 潜帧，`shift=6`） | `ar_flowmap/utils/sdpa_patch.py:138` (`warp_t`, `make_shifted_grid`)<br>`ar_flowmap/models/causal_wan_hooks.py:248` (`CausalWanFlowWrapper`) |
| Sec. 4.3, App. C.3 | Uncertainty Head（block $\ell=10$ 帧内 Transformer + 高斯 NLL） | `ar_flowmap/models/uncertainty_head.py:17` (`UncertaintyHead`)<br>`ar_flowmap/models/uncertainty_head.py:114,128` (`compute_patch_mse_residual`, `uncertainty_nll_loss`) |
| App. C.3 | $3\times 3$ 均值池化 + 7×64 noise bins 线性插值归一化（无上截断） | `ar_flowmap/models/uncertainty_head.py:139,150` (`smooth_uncertainty_3x3`, `UncertaintyNormalizer`)<br>`ar_flowmap/trainers/train_uncertainty.py:76` (`calibrate_normalizer_64bins`) |
| Sec. 4.3, Eq. (1) | Patch-wise Soft Skip（注入 CFG 负分支 block 10） | `ar_flowmap/models/causal_wan_hooks.py:432` (`forward_chunk_readonly_kv`)<br>`ar_flowmap/guidance/guided_teacher.py:49` (`GuidedARTeacher.predict_guided_chunk`) |
| Sec. 4.2, App. C.4 | 在线 Drift Model $v_\psi$（仅 $i>1$ chunks，$n=5$ 步更新） | `ar_flowmap/losses/piflow_loss.py:179` (`compute_drift_model_loss`)<br>`ar_flowmap/trainers/stage2_piflow.py:328` (Phase B 循环) |
| Sec. 4.4, Eq. (2) | 统一引导目标速度 $v^\star = v_\phi + (w-1)(v_\phi - v_\phi^-) + (\gamma-1)(v_\phi - v_\psi)$ | `ar_flowmap/guidance/guided_teacher.py:49` (`GuidedARTeacher.predict_guided_chunk`) |
| App. C.2, C.5, Eq. (4) | $\pi$-Flow（$K=128$ 离散速度策略 + 闭式积分 + $M=8$ 源状态 + 最大跳跃 0.5） | `ar_flowmap/models/piflow_policy.py:16,187` (`DiscreteVelocityHead`, `PiFlowStudent`)<br>`ar_flowmap/losses/piflow_loss.py:14,45` (`sample_source_and_target_indices`, `compute_piflow_chunk_loss`) |
| App. C.2, C.5 | Finite-Difference MeanFlow（零初始化 $r$ 嵌入 + 免 JVP 单步有限差分 + 自适应加权 + Stage 2 确定性跳跃） | `ar_flowmap/models/meanflow_policy.py:32,76` (`TargetTimeEmbedding`, `MeanFlowStudent`)<br>`ar_flowmap/losses/meanflow_loss.py:25,79,122,163` (`sample_meanflow_times`, `compute_fd_meanflow_target`, `build_sf_meanflow_source_states`, `compute_meanflow_chunk_loss`) |
| Sec. 4.4 | 两阶段蒸馏：Stage 1 Teacher-Forcing → Stage 2 Self-Forcing | $\pi$-Flow: `ar_flowmap/trainers/stage1_piflow.py:139` / `stage2_piflow.py:135`<br>MeanFlow: `ar_flowmap/trainers/stage1_meanflow.py:124` / `stage2_meanflow.py:138` |
| Sec. 5.1, App. C.6 | 5s 4-NFE 推理、30s Deep Forcing 推理与多维评测 | `ar_flowmap/inference/sample_piflow.py` / `sample_30s_deepforcing.py`<br>`ar_flowmap/eval/eval_vbench_parallel.py`, `eval_vbench.py`, `eval_diversity.py` |

---

## 2. 论文方法全景（3 分钟理解核心逻辑）

### 2.1 问题设定
- 自回归（AR）视频扩散模型把一段干净视频潜变量按时间均分为 $L=7$ 个 chunk：$x_0 = (x_0^1, \dots, x_0^7)$（在 Wan2.1-1.3B 480p 下每个 chunk 含 3 个潜帧，共 21 潜帧 = 81 像素帧，$832\times 480$，潜变量形状 `[B, 21, 16, 60, 104]`）。
- 每个 chunk 通过因果 KV-Cache 条件化在前面的历史 $x_0^{<i}$ 上，采用线性 Rectified Flow 插值：
  $$x_t^i = (1 - t) x_0^i + t x_1^i, \quad x_1^i \sim \mathcal{N}(0, I), \quad t \in [0, 1]\; (0=\text{干净},\; 1=\text{纯噪})$$
  AR Teacher $v_\phi(x_t^i, t \mid x_0^{<i})$ 预测速度目标 $x_1^i - x_0^i$，概率流 ODE 逆时间从较噪 $s$ 积分到较干净 $t$（$0 \le t < s \le 1$）：
  $$\Phi_{t \leftarrow s}(x_s^i \mid x_0^{<i}) = x_s^i - \int_t^s v^\star(x_\tau^i, \tau \mid x_0^{<i})\, d\tau$$
- **研究目标**：**完全不使用 DMD（Distribution Matching Distillation）和 14B 双向教师**，仅用 **1.3B 因果 AR 教师**和纯 FlowMap 蒸馏，训练出每 chunk 仅需 **4-NFE（推理无 CFG）** 的学生模型，使其画质匹敌 14B DMD 且保留教师的高样本多样性。

### 2.2 独立 AR FlowMap 蒸馏的两大失败根因（Section 4.1）
1. **滚动漂移（Rollout Drift）**：Stage 1（Teacher-Forcing）只看真实历史 $x_0^{<i}$，测试时误差逐 chunk 累积。进入 Stage 2（Self-Forcing）喂入学生自生成的漂移历史 $\hat{x}_0^{<i}$ 后，由于 AR Teacher $v_\phi(x_t^i, t \mid \hat{x}_0^{<i})$ 仅在干净历史上训过，面对已漂移的历史只会“顺着错误继续生成”，无法像 SF-DMD 的双向教师那样从全局序列角度拉偏纠错。
2. **运动区域的高复杂度速度场（High Lipschitz Velocity on Motion Patches）**：论文 Proposition 1 证明后验协方差 $\Sigma_t = \operatorname{Cov}(x_0 \mid x_t)$ 越大，速度场 Jacobian 范数 $\|\nabla_{x_t} v\|_{\text{op}}$ 下界越高，且流匹配均方残差 $\mathbb{E}[\|r\|^2 \mid x_t] = \frac{1}{t^2}\operatorname{tr}\Sigma_t$ 直接刻画不确定度。第 2 个 chunk 之后静态背景已被前序帧锁死，不确定度集中在运动物体上；而文本提示几乎不含帧间细粒度运动信息，因此标准 CFG 在第 2 个 chunk 之后**无法平滑速度场**，导致少步学生生成运动物体时发糊或畸变。

### 2.3 论文的两项核心改进与统一两阶段配方（Sections 4.2–4.4）
两项改进都**只修改教师速度场 $v^\star$**，不改学生主干，可直接插入 $\pi$-Flow / MeanFlow / CD 任意 FlowMap 目标：
1. **Motion-Aware Guidance（Stage 1 & 2 全程开启，$w=5$）**：在冻结条件教师 block $\ell=10$ 特征上预训练一个轻量 Uncertainty Head 预测逐 patch 不确定度 $u_p$；评估 CFG 负分支 $v_\phi^-$ 时，在 block $\ell=10$ 按 $u_p$ 做逐 patch 软跳跃，仅对高不确定度的运动 patch 施加更强的 Skip-Layer Guidance，平滑其速度场。
2. **Anti-Drifting Guidance（Stage 2 且仅非首块 $i>1$ 开启，$\gamma=5$）**：在线维护一个从 AR Teacher 初始化的辅助漂移模型 $v_\psi$，在学生自生成 rollout（$i>1$）上做流匹配训练以拟合学生的漂移方向，再将其作为负向引导分支把教师目标推向远离漂移的方向：
   $$v^\star = v_\phi + (w - 1)(v_\phi - v_\phi^-) + (\gamma - 1)(v_\phi - v_\psi)$$

---

## 3. 逐模块深度拆解：论文公式 ↔ 代码实现

### 3.1 因果主干封装、只读广播 KV-Cache 与 Hopper FA3 加速

**涉及文件**：
- `ar_flowmap/utils/sdpa_patch.py`
- `ar_flowmap/models/causal_wan_hooks.py`

#### （1）时间步偏移与网格（`sdpa_patch.py:138-156`）
- **论文约定**：`shift = 6` 的时间偏移函数把均匀进度 $u \in [0, 1]$ 映射到噪声水平 $\sigma \in [0, 1]$（`0=clean, 1=noise`），并划分 $K=128$ 个固定噪声区间 $0 = \tau_0 < \tau_1 < \dots < \tau_{128} = 1$：
  $$\sigma(u) = \frac{6u}{1 + 5u}, \qquad \tau_k = \sigma(k / 128)$$
- **代码实现**：`warp_t(u, shift=6.0)`、`unwarp_t(sigma, shift=6.0)` 与 `make_shifted_grid(num_intervals=128, shift=6.0)`。传给 Wan2.1 正弦时间嵌入前统一乘以 `1000.0`（保留连续 `float32` 避免 128 细分网格的整数截断误差，见 `causal_wan_hooks.py:274`）。

#### （2）Hopper cuDNN FlashAttention-3 替换（`sdpa_patch.py:32-135`）
- 上游 `Causal-Forcing` 中的 `WanT2VCrossAttention` 直接调用 `flash_attention()`。当环境未安装 `flash_attn` 包时，`patch_wan_attention_if_needed()`（line 118）将其 monkey-patch 为 `sdpa_flash_attention_fallback()`（line 32）。
- 关键性能点：在 H100 上，PyTorch 2.8 的 `sdpa_kernel([CUDNN, FLASH, ...])` 默认仍会走 FA2；我们在 `sdpa_patch.py:72-95` 改用**独占 `with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):`**（仅在 `RuntimeError` 时回退 FA2），强行触发 Hopper cuDNN FA3 内核，chunk 级自注意力前/反向从 `18.9 / 55.5 ms` 降至 `10.1 / 27.1 ms`（实测提速 ~2×）。

#### （3）`CausalWanFlowWrapper` 的双执行模式与软跳跃 Hook（`causal_wan_hooks.py:248-568`）
统一全仓库的视频潜变量布局为 **`[B, F, C, H, W]`**（如 `[B, 21, 16, 60, 104]` 或单 chunk `[B, 3, 16, 60, 104]`），提供两种数学等价（实测误差 `vel_mean=0.0065`）的执行模式：

1. **Packed Teacher-Forcing 模式**（`forward_teacher_forcing_packed`, line 458）：
   - 将干净历史 `[B, 21, ...]` 与含噪视频 `[B, 21, ...]` 拼成长序列 `[B, 2*32760, D]`，使用 `CausalWanModel._prepare_teacher_forcing_mask` 构造的 FlexAttention `BlockMask` 一次前向同时算完 7 个 chunk。
   - 用于 **Stage 0 Uncertainty Head 训练与 64-bin 标定**（batch=1 时一次前向覆盖全部 21 帧）。
   - 注意软跳跃和特征截获都**严格只作用在后半段含噪 token** `x[:, half_len:]` 上（line 545-555），保证与逐 chunk KV-Cache 推理完全等价。

2. **只读广播 KV-Cache 模式**（`forward_chunk_readonly_kv`, line 379 + `_self_attn_readonly_kv`, line 164）：
   - **为什么不用上游原地写入的 `kv_cache`？** 在 $\pi$-Flow 训练中，同一个 batch 大小 $B=1$ 的历史 $h_c$ 需要被同一 chunk 的 $M=8$ 个源状态（`micro_batch = 4`）同时查询，且学生需要开启梯度检查点（`gradient_checkpointing`）；上游 `CausalWanSelfAttention` 会原地覆盖 `kv_cache["k"][:, start:end] = roped_key`，在训练期既不支持 $B \to B \cdot m$ 广播，又会触发 autograd 原地修改报错。
   - **实现方案**：
     - 先在 `torch.no_grad()` 下调用 `cache_clean_video_prefix()`（line 352）把前 6 个 chunk（18 潜帧 = `28,080` tokens）的干净 K/V 一次性写入 `kv_cache`；
     - 在 `_self_attn_readonly_kv()`（line 164-200）中，**只读切片** `kv_cache["k"][:, hist_start:history_len]`，当查询 batch `b` 是缓存 batch 的整数倍时自动 `repeat_interleave`，与当前 chunk 的 `(roped_k, v)` 用 `torch.cat` 拼成临时 `full_k, full_v` 送入注意力计算，**绝不修改 `kv_cache` 内容**；
     - 在 `_block_forward_readonly_kv()`（line 203）中，若传入 `crossattn_cache=None`（训练 Student / Drift 时必须如此），则实时计算 `k, v` 保证文本投影和 Cross-Attention 获得完整梯度；冻结 Teacher 则复用 `crossattn_cache` 提速。
   - **Block-$\ell$ 特征提取与 Eq. (1) 软跳跃（line 402-442）**：
     ```python
     # 1. 进入 block l 前缓存跳连输入 z_skip
     z_skip = x_tok if (soft_skip_block_idx is not None and block_idx == soft_skip_block_idx) else None
     # 2. 正常执行 block l（支持选择性梯度检查点）
     x_tok = _block_forward_readonly_kv(...)
     # 3. Eq. (1) 逐 patch 软跳跃: z = z_no_skip + u * (z_skip - z_no_skip)
     if z_skip is not None and soft_skip_weight is not None:
         x_tok = x_tok + u * (z_skip - x_tok)
     # 4. 正向分支截获 block l 输出特征（detach）供 UncertaintyHead 使用
     if return_block_idx is not None and block_idx == return_block_idx:
         captured_feat = x_tok.detach()
     ```
   - 同时通过 `CausalWanFlowWrapper.forward(mode=...)`（line 560）暴露统一入口，保证 PyTorch `DDP` 能拦截梯度反传钩子。

---

### 3.2 Motion-Aware Guidance 与 Uncertainty Head

**涉及文件**：
- `ar_flowmap/models/uncertainty_head.py`
- `ar_flowmap/trainers/train_uncertainty.py`

#### （1）网络结构 `UncertaintyHead`（`uncertainty_head.py:17-111`）
- **论文方法**：在冻结条件 Teacher 的 block $\ell=10$ detached 特征上挂接单层 **frame-local Transformer layer**，对每帧每个 $2\times 2$ 潜变量 patch（$60/2 \times 104/2 = 30 \times 52 = 1560$ patches）预测标量对数不确定度 $\hat{u}_p$。
- **代码与张量流**：
  1. 输入 `block_feat: [B, F * 1560, 1536]`（自动 `.detach().to(self.q.weight.dtype)`，杜绝跨模块 bf16/fp32 冲突），reshape 为帧内独立序列 **`[B * F, 1560, 1536]`**（仅在单帧空间内做自注意力，不跨帧混淆）；
  2. 将噪声水平 `sigma: [B, F]` 经 `sinusoidal_embedding_1d -> time_mlp` 生成 6 组 AdaLN 调制系数（使头能适配 Proposition 1(ii) 中 $\frac{1}{t^2}\operatorname{tr}\Sigma_t$ 随 $t$ 的尺度变化）；
  3. 经过 12-head QK-Norm 自注意力（`F.scaled_dot_product_attention`）+ 残差 + 4× GELU FFN + `LayerNorm -> Linear(1536, 1)`，输出 `float32` 对数不确定度 **`u_hat: [B, F, 1560]`**（输出投影零初始化，避免初期 $\exp(-\hat{u}_p)$ 爆炸）。

#### （2）高斯 NLL 训练（`uncertainty_head.py:114-136` & `train_uncertainty.py:347-460`）
- `compute_patch_mse_residual(v_pred, v_target)`（line 114）：把残差 `[B, F, 16, 60, 104]` view 为 `[B, F, 16, 30, 2, 52, 2]`，沿通道与 $2\times 2$ 空间维求均方得 `e_p: [B, F, 1560]`。
- `uncertainty_nll_loss(u_hat, e_p)`（line 128）：将 $\hat{u}_p$ 温和限幅在 `[-12, 12]` 后计算 `0.5 * (e_p * exp(-u_hat) + u_hat).mean()`。
- `train_uncertainty.py`：8 卡 DDP（`micro_bs=1 × 8 GPUs = global_bs=8`），在 `WanTarShardDataset` 上对每个 chunk 独立采样偏移噪声 $\sigma_c \sim \text{warp}_6(\text{Uniform}(0.01, 0.99))$，用冻结 Teacher Packed-TF 一次产出 `(v_pred, block_feat)`，更新 `UncertaintyHead`（300 步 cosine LR `1e-4 → 1e-5`，先落盘 `uncertainty_head_raw.pt`）。

#### （3）3×3 平滑与 64-bin 线性插值归一化（`uncertainty_head.py:139-239` & `train_uncertainty.py:76-188`）
- **平滑** `smooth_uncertainty_3x3()`（line 139）：reshape 到 `[B*F, 1, 30, 52]` 做 `F.avg_pool2d(..., kernel_size=3, stride=1, padding=1, count_include_pad=False)`（注意必须关闭 `count_include_pad`，否则负值 $\hat{u}_p$ 与边缘 `0.0` 混合会产生虚假高权重红边框）。
- **64-bin 标定** `calibrate_normalizer_64bins()`（`train_uncertainty.py:76`）：在 `noise_grid = warp_6(linspace(0.01, 1.0, 64))` 的 64 个噪声水平上，8 卡分布式统计每个 `(chunk_idx ∈ 0..6, bin_idx ∈ 0..63)` 的 $\tilde{u}_p$ 全局均值 `mu[7, 64]` 与标准差 `std[7, 64]`，并抽检裁剪后实测均值。
- **蒸馏期调用** `UncertaintyNormalizer.compute_skip_weights()`（line 218）：对任意连续噪声 `sigma`，用 `torch.searchsorted` 在 `noise_grid` 中找左右邻 bin 做线性插值得到 $(\mu, \sigma)$，再算：
  ```python
  z = (u_tilde - mu_bf.unsqueeze(-1)) / (std_bf.unsqueeze(-1) + 1e-6)
  u_p = torch.clamp(0.5 + 0.5 * z, min=0.0)   # 仅下截断于 0，无上截断！
  return u_p.reshape(b, f * n_p, 1)           # [B, F*1560, 1]
  ```
- **零训练诊断** `run_phase1_diagnostics()`（`train_uncertainty.py:191`）：自动输出论文 Fig. 5 风格的帧+热力图叠加图（`fig5_uncertainty_block10.png`）与 Fig. 4 风格的 Chunk 0/1 归一化 Lipschitz 比值曲线（`fig4_lipschitz_block10.png`）。

---

### 3.3 统一引导教师 `GuidedARTeacher`（Eq. 1 + Eq. 2）

**涉及文件**：`ar_flowmap/guidance/guided_teacher.py`

- **论文公式（Eq. 2）**：
  $$v^\star(x_t^i, t \mid h) = v_\phi + (w - 1)(v_\phi - v_\phi^-) + (\gamma - 1)(v_\phi - v_\psi)$$
- **代码实现** `GuidedARTeacher.predict_guided_chunk()`（line 49-148）：
  1. **正向分支 $v_\phi$**（line 80-95）：调用 `self.teacher.forward_chunk_readonly_kv(..., prompt_embeds=pos_embeds, kv_cache=kv_cache_pos)`；当 `guidance_mode == "motion_aware"` 时传入 `return_block_idx=10` 同步拿到 detached 的 `block_feat`。
  2. **CFG / Motion-Aware 负分支 $v_\phi^-$**（line 101-125）：
     - 若 `guidance_mode == "motion_aware"`：把 `block_feat` 送入 `uncertainty_head` + `uncertainty_normalizer` 算出逐 patch 权重 `skip_u: [B_q, 4680, 1]`，并在调用负分支时设置 `soft_skip_block_idx=10, soft_skip_weight=skip_u`；
     - 若 `guidance_mode == "skip_layer"`（Table 5/7 消融）：构造常数张量 `fixed_skip_weight`；
     - 若 `guidance_mode == "cfg"`（Table 6 消融）：`soft_skip_block_idx=None`（退化为纯 CFG）；
     - 累加 `(w - 1.0) * (v_pos - v_neg)`（默认 $w = 5$）。
  3. **Anti-Drifting 负分支 $v_\psi$**（line 128-137）：
     - **严格条件守卫**：`if drift_model is not None and gamma != 1.0 and chunk_idx > 0:`——确保 Stage 1（$\gamma=1$）和 Stage 2 首块（`chunk_idx == 0`，无历史漂移）均不触发；
     - 用**正向文本提示 `pos_embeds`** 与 `kv_cache_drift` 评估在线漂移模型 `v_drift`，累加 `(gamma - 1.0) * (v_pos - v_drift)`（Stage 2 默认 $\gamma = 5$）。

---

### 3.4 $\pi$-Flow 离散速度策略（$K=128$）与损失实现

**涉及文件**：
- `ar_flowmap/models/piflow_policy.py`
- `ar_flowmap/losses/piflow_loss.py`

#### （1）`DiscreteVelocityHead` 与单矩阵融合闭式积分（`piflow_policy.py:16-184`）
- **论文方法（附录 C.2, 引用 PDD [33]）**：学生定义在 $K=128$ 个固定噪声区间上的离散速度策略 $\pi_\theta(j \mid x_s^i, s, h)$，将主干最终线性头（`1536 → 64`）复制扩展 128 份，使得任意区间 $[t, s]$ 的学生流映射是闭式加权求和：
  $$\Phi_{t \leftarrow s}^\theta(x_s^i \mid h) = x_s^i - \sum_{j} \Delta\tau_j \, \pi_\theta(j \mid x_s^i, s, h)$$
- **代码实现亮点**：
  - **复制初始化** `from_causal_head()`（line 61）：把预训练 `CausalHead` 的 `modulation` 与线性层 `weight [64, 1536]`, `bias [64]` 精确复制到 `self.weight [128, 64, 1536]`, `self.bias [128, 64]`，并冻结原 `backbone.model.head`（line 206）避免死参数。
  - **单区间可微预测** `predict_interval_velocity(..., interval_idx)`（line 110）：按每个样本的目标区间索引 `interval_idx: [B]` 取出 `w_sel = self.weight[interval_idx]`，用一次 `torch.bmm(h_mod, w_sel.transpose(1, 2))` 输出带梯度的速度 `[B, 3, 16, 60, 104]`。
  - **单矩阵融合闭式积分** `integrate_delta_x(..., start_idx, end_idx, end_fraction)`（line 133）：
    - 暴力做法是算出全部 128 个 `[B, 3, 16, 60, 104]` 再加权求和（显存暴涨 128×）；
    - 我们利用线性叠加性质，先把 `[end_idx, start_idx)` 内各区间的步长权重 `weights [B, 128]` 直接融合到参数空间：
      ```python
      w_eff = torch.einsum("bk,kpd->bpd", weights, self.weight.float()).to(h_mod.dtype)
      b_eff = torch.einsum("bk,kp->bp", weights, self.bias.float()).to(h_mod.dtype)
      proj = torch.bmm(h_mod, w_eff.transpose(1, 2)) + b_eff.unsqueeze(1)
      ```
      **数学 100% 等价，显存和计算量降低 128 倍！**
    - `end_fraction` 精确控制积分终点：
      - `0.0`：积分到目标区间上界 $\tau_{j+1}$（纯 Euler）；
      - `0.5`：积分到目标区间中点 $t_{\text{mid}} = \frac{1}{2}(\tau_j + \tau_{j+1})$（默认训练用，二阶中点精度且在 $j=0$ 时仍严格 $>0$，避开 $t=0$ 奇点）；
      - `1.0`：积分到目标区间下界 $\tau_j$（用于推理大步跳跃和中间源状态构造）。

#### （2）4-NFE 采样与零额外 NFE 提取 $M=8$ 源状态（`piflow_policy.py:261-379`）
- `PiFlowStudent.sample_chunk()`（line 261）：在 $K=128$ 网格上，4-NFE 推理按步长 `step_stride = 32` 确定性跳跃 **`128 → 96 → 64 → 32 → 0`**（对应 `shift=6` 下的 $\sigma \in \{1.0, 0.947, 0.857, 0.667, 0.0\}$），每步只做一次主干前向 + 一次融合线性投影。
- **Stage 2 源状态提取技巧**：当传入 `return_trajectory_states=True, num_source_states=8` 时，除了记录 4 个主采样节点 `{128, 96, 64, 32}` 外，在每个大步内部直接复用当次前向的 `(x_tok, e_head)` 调 `integrate_delta_x` 做步长 16 的闭式子跳，**零额外主干 NFE** 即可抽出全部 $M=8$ 个 on-policy 源状态 `{128, 112, 96, 80, 64, 48, 32, 16}`！
- `PiFlowStudent.sample_video()`（line 333）：串行跑完 7 个 chunk，每生成完一个 chunk `x0_chunk` 就调用 `backbone.cache_clean_chunk()` 以 `sigma=0` 写入 KV-Cache 供后续 chunk 条件化。

#### （3）Eq. (4) LSD 损失与附录 C.4 漂移损失（`piflow_loss.py`）
- **源-目标区间采样** `sample_source_and_target_indices()`（line 14）：对每个源网格点 $b \in \{128, 112, \dots, 16\}$，在 $[\max(0, b - 64), b - 1]$ 内均匀采目标区间 $j$，精确满足最大跳跃 $L_{\max}/K = 64/128 = 0.5$。
- **逐 chunk / sub-batch 反传** `compute_piflow_chunk_loss()`（line 45）：
  1. 把 $M=8$ 个源状态按 `state_micro_batch=4` 拆成 2 个子批，拼成 `[4, 3, 16, 60, 104]`；
  2. 在 `with torch.amp.autocast("cuda", dtype=torch.bfloat16):` 内跑可微学生前向 `student(...)` 得 `(pi_pred, x_tok, e_head, grid_sizes)`，随后在 `torch.no_grad()` 下闭式积分到 `x_t_hat` 并查询 `guided_teacher.predict_guided_chunk` 得 detached 目标 `v_star`；
  3. **退出 `autocast` 后**再算 `F.mse_loss(pi_pred.float(), v_star.float())` 并按 `backward_scale` 调用 `.backward()`；
  4. 通过 `sync_on_last` 标志让 DDP 在整个 `grad_accum × 7 chunks × 2 sub-batches = 56` 次子反传中，前 55 次全部走 `student.no_sync()`，仅最后 1 次做全局梯度 AllReduce，大幅降低通信开销并把峰值激活显存锁死在单 chunk 级别。
- **在线 Drift Model 损失** `compute_drift_model_loss()`（line 179）：
  - 输入学生生成的干净 rollout `x_hat: [1, 21, 16, 60, 104]`（detach），先调用 `drift_raw.cache_clean_video_prefix` 缓存前 6 个 chunk 历史；
  - 遍历非首块 **`c_idx in range(1, 7)`**（严格对应论文 $i > 1$），独立采样偏移噪声 $\sigma_c$ 加噪并走只读 KV-Cache（`crossattn_cache=None`）计算流匹配 MSE 损失，逐 chunk 反传并同样用 `no_sync()` 控制仅在最后一个 grad_accum 的最后一个 chunk 做一次 DDP 同步。

---

### 3.5 两阶段训练脚本与 8×H100 分布式工程细节

**涉及文件**：
- `ar_flowmap/trainers/stage1_piflow.py`
- `ar_flowmap/trainers/stage2_piflow.py`

#### （1）Stage 1：Teacher-Forcing $\pi$-Flow（`stage1_piflow.py`）
- 模型配置：冻结 `teacher`（BF16）+ 冻结 `UncertaintyHead`（BF16）+ 可训练 `PiFlowStudent`（FP32 主权重 + BF16 autocast + 全层激活检查点 + DDP + AdamW `lr=1e-5`）。
- 单次更新数据流（共 64 updates，全局 `bs=32 = 1 × 8 GPUs × grad_accum 4`）：
  1. 从 `WanTarShardDataset` 取干净视频 `clean_vid` 与预编码 `pos_emb`；
  2. 为 `student_kv`、`teacher_kv_pos`、`teacher_kv_neg` 缓存 chunks `0..5` 的干净历史；
  3. 对每个 chunk `c ∈ 0..6`，用 `build_tf_source_states()`（line 123）给干净 chunk 加噪构造 $M=8$ 个源状态，调用 `compute_piflow_chunk_loss`（`w=5, gamma=1`）累积梯度；
  4. 梯度裁剪（`max_norm=1.0`）+ `optimizer.step()`；每 16 步保存 checkpoint（`backbone_state_dict` bf16 + `policy_head_state_dict` fp32），第 16、64 步在 rank 0 渲染 4-NFE 预览 MP4 与拼图。

#### （2）Stage 2：Self-Forcing $\pi$-Flow + Online Anti-Drifting（`stage2_piflow.py`）
- 模型配置：
  - `student`：加载 Stage 1 `stage1_final.pt`，FP32 主权重 + DDP + **`ZeroRedundancyOptimizer(Adam, lr=2e-6, betas=(0, 0.999))`**（ZeRO-1 将 FP32 优化器状态分片到 8 卡，省下 ~10 GB/卡）；
  - `drift_model`：加载 AR Teacher `ar_diffusion.pt`，FP32 主权重 + DDP + **`ZeroRedundancyOptimizer(Adam, lr=4e-7, betas=(0, 0.999))`**（`2e-6 / n`, $n=5$）；
  - `text_enc (umT5-XXL)`：常驻 CPU，每步顶部调 `batch_encode_on_gpu()`（line 211）一次性编完本步所需的 `4 + 4×4 = 20` 条 VidProM prompt 后立即 `.to("cpu")`，省下 11.4 GB 显存；
  - 4 套历史 KV-Cache 精确分配 `max_seq_len = 18 * 1560 = 28080`（仅存 chunks `0..5`）。
- 严格对应附录 C.4 的单步双阶段循环（共 64 updates）：
  - **Phase A（Student 更新 1 步，line 299-368）**：对 `ga = 0..3`，用当前 Student（`eval`, `no_grad`）跑 4-NFE 自回归 rollout 得到 `(x_hat_0, all_source_states)`，把 `(x_hat_0, pos_emb)` 暂存到 CPU 列表 `reused_rollouts`；在 `x_hat_0` 上缓存 4 套历史 KV；遍历 chunks `0..6` 算并反传 Eq. (4) 损失（`w=5`，`c > 0` 时启用 `drift_raw` 且 $\gamma = 5$）；裁剪并 `student_opt.step()`，立刻 `zero_grad(set_to_none=True)` 释放 5.7 GB 梯度显存。
  - **Phase B（Drift Model 更新 $n=5$ 步，line 370-423）**：
    - `d_step == 0`：从 `reused_rollouts` 取出 Phase A 刚用过的 4 条 rollout，调用 `compute_drift_model_loss` 更新 $v_\psi$ 1 步；
    - `d_step == 1..4`：每步用**已更新的 Student**（`no_grad`, 4-NFE）在新 prompt 上重新生成 4 条 fresh rollout，调用 `compute_drift_model_loss` 更新 $v_\psi$ 1 步，每步结束即 `drift_opt.zero_grad(set_to_none=True)`。
- 同时通过 CLI 参数 `--disable_antidrift`（置 $\gamma=1, n=0$）与 `--guidance_mode cfg` 直接支持论文 Table 4 & Table 6 消融实验。

---

### 3.6 数据、5s/30s 分布式推理与评测实现

**涉及文件**：
- `ar_flowmap/utils/data.py`
- `ar_flowmap/inference/sample_piflow.py`、`sample_30s_deepforcing.py`
- `ar_flowmap/eval/eval_vbench.py`、`eval_vbench_parallel.py`、`eval_diversity.py`

1. **数据读取**（`data.py`）：
   - `WanTarShardDataset`（line 21）：初始化时仅扫 tar 索引表，按 worker PID 懒打开 `TarFile` 句柄（兼容多 worker `DataLoader` 与 `DistributedSampler`），严格使用 `torch.load(..., weights_only=True)`，并将 `latent.pt` 从 `[16, 21, 60, 104]` 转置为统一布局 `[21, 16, 60, 104]`。
   - `load_wan_vae()`（line 202）：用 `torch.device("meta")` 直接构造 `WanVAE_` 并以 `weights_only=True` 加载 `Wan2.1_VAE.pth`；`decode_latents_to_uint8()`（line 243）完成反归一化与像素解码。
2. **5s 三模式统一采样器**（`sample_piflow.py`）：
   - 按 `(prompt_idx, seed)` 全量任务列表跨卡均匀切片（`tasks[rank::world_size]`），支持断点续跑（跳过已存在 mp4）与 VBench 标准命名 `{short_prompt}-{seed}.mp4`。
   - 统一支持三种模式同条件对比：`--mode piflow`（本方法 4-NFE 确定性）、`--mode dmd`（官方 `causal_forcing.pt` 4-NFE 重加噪 `shift=5`）、`--mode teacher`（AR Teacher 32 步 Euler CFG `shift=6, w=5`）。
3. **30s Deep Forcing 长视频推理**（`sample_30s_deepforcing.py`）：
   - 复用 `third_party/DeepForcing` 的 `CausalWanModel`（`local_attn_size=21, sink_size=10, PC_capacity=1560*16, PC_window=1560*4`）执行 Deep Sink 旋转位置相位重对齐与 Participative Compression KV 裁剪；
   - `forward_deepforcing_chunk()`（line 103）把我们训练好的 `backbone_state_dict` 与 `DiscreteVelocityHead` 无缝挂载到 Deep Forcing 骨干上，以 4-NFE/chunk 连续自回归生成 126 潜帧（42 chunks ≈ 31s）并自动支持与官方 DMD 同脚本对照。
4. **多维自动评测**（`eval/`）：
   - `eval_vbench.py`：封装官方 `vbench` 套件，内置官方 16 维度归一化上下界与加权公式（`Quality` 7 维加权、`Semantic` 9 维均分、`Total = (4*Q + S)/5`）；30s 模式自动将每条 30s 视频等分切为 16 个 ~2s clip，除 7 项均分外额外按 clip 编号精确计算 **$\Delta\text{IQ}, \Delta\text{AQ} = \text{mean}(\text{clip}_{13..15}) - \text{mean}(\text{clip}_{0..2})$**。
   - `eval_vbench_parallel.py`：把 16 维度按耗时均衡分配到 8 张 GPU 并行运行并自动聚合输出 `summary_16dim.json`（总耗时从单卡 ~3h 压缩至 ~20 min）。
   - `eval_diversity.py`：使用 `facebook/vjepa2-vitl-fpc64-256`（原生 `transformers` `get_vision_features`）与 `MCG-NJU/videomae-base` 对每个 prompt 的 5 个 seed 视频计算 $\binom{5}{2}=10$ 对成对余弦距离（$1 - \cos$）与 L2 距离。

---

## 4. 关键复现命令速查

> 说明：统一调用本地 NVMe 上的虚拟环境 `/opt/tiger/arflowmap_venv/bin/python`（训练/推理/多样性评测）与 `/opt/tiger/vbench_venv/bin/python`（官方 VBench 评测）。

```bash
export PROJ=/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap
export PY=/opt/tiger/arflowmap_venv/bin/python
export VBPY=/opt/tiger/vbench_venv/bin/python
export PYTHONPATH="$PROJ"
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. Stage 0: Uncertainty Head 训练 + 64-bin 标定 + Fig.4/5 诊断 (8xH100, ~16 min)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.train_uncertainty \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" \
  --steps 300 --calib_videos 64

# 2. Stage 1: Teacher-Forcing π-Flow 蒸馏 (8xH100, 64 updates, ~4.7 h)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage1_piflow \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" \
  --uncertainty_ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"

# 3. Stage 2: Self-Forcing π-Flow + Anti-Drifting Guidance (8xH100, 64 updates, n=5, ~10.3 h)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.trainers.stage2_piflow \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" \
  --stage1_ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt" \
  --uncertainty_ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt"

# (可选消融) 关闭 Anti-Drifting: 追加 --disable_antidrift
# (可选消融) 退化为纯 CFG:    Stage 1/2 追加 --guidance_mode cfg

# 4. 5s 全量 946x5 采样 + 8 卡并行 16 维度 VBench + 多样性评测
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m ar_flowmap.inference.sample_piflow \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" --mode piflow \
  --ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt" \
  --prompt_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension_extended.txt" \
  --vbench_names_file "$PROJ/third_party/Self-Forcing/prompts/vbench/all_dimension.txt" \
  --seeds 0 1 2 3 4 \
  --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos"

"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench_parallel.py" \
  --video_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos" \
  --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/vbench_16dim"

"$PY" "$PROJ/ar_flowmap/eval/eval_diversity.py" \
  --video_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/videos" \
  --output_json "$PROJ/outputs/p0_causal_forcing_piflow/eval_full_vbench_ours_stage2/diversity.json"

# 5. 30s Deep Forcing 采样 + 16-clip VBench-Long (ΔIQ / ΔAQ)
"$PY" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m ar_flowmap.inference.sample_30s_deepforcing \
  --config "$PROJ/configs/p0_causal_forcing_piflow.yaml" --mode piflow \
  --ckpt "$PROJ/outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt" \
  --num_prompts 16 --seeds 0 1 \
  --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_30s_16p/ours_stage2_piflow"

"$VBPY" "$PROJ/ar_flowmap/eval/eval_vbench.py" --mode 30s \
  --video_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_30s_16p/ours_stage2_piflow" \
  --output_dir "$PROJ/outputs/p0_causal_forcing_piflow/eval_30s_16p/vbench_ours_stage2_piflow"
```
