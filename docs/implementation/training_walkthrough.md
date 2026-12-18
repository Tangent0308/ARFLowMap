# AR Video FlowMap Distillation — 从回车启动到模型落盘的全流程源码精讲

> **对应论文**：*Analyzing and Improving FlowMap Distillation of Autoregressive Video Models*（[arXiv:2611.31164v1](https://arxiv.org/abs/2611.31164)）  
> **代码根目录**：`/mnt/bn/strategy-mllm-train/user/tanyue/ARVideoFlowMap`  
> **主配置文件**：[`configs/p0_causal_forcing_piflow.yaml`](../../configs/p0_causal_forcing_piflow.yaml)  
> **阅读方式**：本文按**真实程序运行时的单线程执行轨迹**从头写到尾——你敲下启动命令后，代码从第 1 行走到哪、**为什么要进入下一个函数**、进去后每行张量怎么变、算完带着什么返回值回到主流程，全部无缝衔接；所有代码文件、类与函数名均已附上可点击直达的相对路径与行号锚点（兼容 VS Code Remote 与 CloudIDE）。

---

## 阅读前只需记住的 3 个全局约定

整个代码库只处理一种数据：一段 5 秒视频经 Wan2.1 VAE 编码后的潜变量。

1. **张量形状**：统一为 **`[B, F, C, H, W]`**。整条 5 秒视频有 `F = 21` 个潜帧（对应 81 像素帧），形状 `[B, 21, 16, 60, 104]`；自回归生成把它切成 **7 个 chunk**，每个 chunk 含 **3 个潜帧**，形状 `[B, 3, 16, 60, 104]`。进入 DiT 后按 `patch_size=(1, 2, 2)` 切块，每帧变成 $30 \times 52 = 1560$ 个 token，单个 chunk 就是 $3 \times 1560 = 4680$ 个 token，隐藏维 $D = 1536$。
2. **噪声与流匹配方向**：$\sigma \in [0, 1]$ 中，`0` 是干净视频，`1` 是纯高斯噪声。加噪公式固定为 $x_\sigma = (1 - \sigma) x_0 + \sigma \epsilon$，网络预测的速度目标固定为 $v = \epsilon - x_0$。把 $\sigma$ 送入 Wan2.1 的正弦时间编码前统一乘 `1000.0`。
3. **为什么要分三个阶段顺序运行？**
   - 我们的最终目标，是把 1.3B 因果 AR 教师 $v_\phi$ 蒸馏成一个每 chunk 只需 4 步（无 CFG）的 $\pi$-Flow 学生（不熟悉 $\pi$-Flow 的话，直接看 Stage 0 之后的 [前置知识：我们用到的 $\pi$-Flow 核心知识点](#前置知识我们用到的-pi-flow-核心知识点从零讲透)）。
   - **Stage 1（Teacher-Forcing 蒸馏）**需要用“运动感知引导（Motion-Aware Guidance）”帮学生学好动态区域——但这要求教师先能识别哪些 patch 是运动区域，所以必须先跑一个 16 分钟的 **Stage 0**，训好一个轻量的 [`UncertaintyHead`](../../ar_flowmap/models/uncertainty_head.py#L17) 并标定好归一化参数，存成 [`uncertainty_head.pt`](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt)。
   - **Stage 1** 拿着 [`uncertainty_head.pt`](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt)，在干净视频历史上训 64 步，得到一个 4 步就能出图的初始学生 [`stage1_final.pt`](../../outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt)。但它没见过自己生成的历史，长视频会漂移。
   - **Stage 2（Self-Forcing + Anti-Drifting）**拿着 [`stage1_final.pt`](../../outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt) 和 [`uncertainty_head.pt`](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt)，让学生自己往前滚着生成历史，同时在线训一个辅助漂移模型 $v_\psi$ 把学生往回拉，再训 64 步，得到最终的 [`stage2_final.pt`](../../outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt)。

下面我们就按 **Stage 0 → Stage 1 → Stage 2 → 推理** 的顺序，像单步调试（debugger step-in / step-out）一样一路走完所有核心代码块。

---

# 第一阶段（Stage 0）：训一个能标出运动区域的 Uncertainty Head

你敲下的第一条训练命令是：
```bash
torchrun --standalone --nproc_per_node=8 -m ar_flowmap.trainers.train_uncertainty --config configs/p0_causal_forcing_piflow.yaml --steps 300 --calib_videos 64
```
程序入口是 [`ar_flowmap/trainers/train_uncertainty.py:main()`](../../ar_flowmap/trainers/train_uncertainty.py#L347)。

### Step 0.1：准备环境、加载冻结教师与新建 UncertaintyHead
进入 [`main()`](../../ar_flowmap/trainers/train_uncertainty.py#L347) 后，程序先初始化 8 卡 DDP、调用 [`load_causal_wan_model`](../../ar_flowmap/models/causal_wan_hooks.py#L66) 加载冻结的 1.3B AR 教师 [`ar_diffusion.pt`](../../assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt)（bf16，不求梯度）并包进 [`CausalWanFlowWrapper`](../../ar_flowmap/models/causal_wan_hooks.py#L248)，再新建待训练的 [`UncertaintyHead`](../../ar_flowmap/models/uncertainty_head.py#L17)（fp32 主权重，包在 DDP 里），并准备好基于 [`WanTarShardDataset`](../../ar_flowmap/utils/data.py#L21) 读取 10 个 `.tar` 合成干净视频分片的 `DataLoader`（每卡 `micro_bs = 1`，8 卡合起来 `global_bs = 8`）。

同时，程序在 rank 0 调用 [`get_or_create_negative_embed`](../../ar_flowmap/utils/data.py#L183) 顺手把负向提示词编码缓存成 [`assets/prompts/wan_neg_embed.pt`](../../assets/prompts/wan_neg_embed.pt)，供后面 Stage 1/2 复用。

### Step 0.2：进入训练循环——先给干净视频加噪，再找冻结教师要两样东西
源码：[`ar_flowmap/trainers/train_uncertainty.py:437-456`](../../ar_flowmap/trainers/train_uncertainty.py#L437)

```python
for batch in loader:
    clean_vid = batch["latent"].to(device=device, dtype=torch.float32)         # [1, 21, 16, 60, 104]
    pos_emb   = batch["prompt_embeds"].to(device=device, dtype=torch.bfloat16) # [1, 512, 4096]
    b, f = clean_vid.shape[:2]

    # 1. 给 7 个 chunk 各自随机抽一个噪声水平，并按 shift=6 偏移（chunk 内 3 帧共用同一噪声）
    u_c = torch.empty((b, num_chunks), device=device, dtype=torch.float32).uniform_(0.01, 0.99)
    sig_bf = warp_t(u_c, shift=shift).repeat_interleave(chunk_frames, dim=1)   # [1, 21]
    eps = torch.randn_like(clean_vid)
    sig_5d = sig_bf.view(b, f, 1, 1, 1)
    noisy_vid = (1.0 - sig_5d) * clean_vid + sig_5d * eps                      # x_t = (1-t)x_0 + t*eps
    target_v  = eps - clean_vid                                                # 真实流匹配速度

    # 2. 让冻结教师跑一遍前向，同时吐出速度预测 v_pred 和第 10 层特征 block_feat
    with torch.no_grad():
        v_pred, block_feat = teacher.forward_teacher_forcing_packed(
            noisy_vid, clean_vid, sig_bf, pos_emb, return_block_idx=skip_block_idx  # block 10
        )
        e_p = compute_patch_mse_residual(v_pred, target_v)                     # [1, 21, 1560]
```

**为什么要这样写？**
- 论文 Proposition 1(ii) 证明：教师预测速度与真实速度之间的均方残差 $\mathbb{E}[\|v_\phi(x_t^i, t \mid x_0^{<i}) - (x_1^i - x_0^i)\|^2 \mid x_t^i] = \frac{1}{t^2}\operatorname{tr}\operatorname{Cov}(x_0^i \mid x_t^i)$，直接衡量教师在每个空间位置有多“不确定”。因为前序干净帧已经把静态背景锁死了，残差大（不确定度高）的地方天然就是运动物体。
- [`warp_t(u, shift=6.0)`](../../ar_flowmap/utils/sdpa_patch.py#L138) 定义为 `6*u / (1 + 5*u)`，把均匀采样映射到 Wan2.1 真实推理时密布的高噪声区间。
- **为什么这里调 [`forward_teacher_forcing_packed`](../../ar_flowmap/models/causal_wan_hooks.py#L458) 而不是逐 chunk 循环？** 因为这里一条视频只需要教师算 1 次，把 `[clean_vid, noisy_vid]` 拼成 `65,520` token 用 PyTorch `flex_attention` 的因果教师强制掩码一次前向，就能同时算完 7 个 chunk（每个含噪 chunk $i$ 只能看到干净 chunk $< i$ 和自己），比 Python 循环 7 次简洁得多。在循环完 30 层 DiT 的第 `10` 层时，`if block_idx == return_block_idx: captured_feat = x[:, half_len:].detach()`（[`causal_wan_hooks.py:544-545`](../../ar_flowmap/models/causal_wan_hooks.py#L544)）只截取后半段**含噪 token** 的特征作为 `block_feat: [1, 32760, 1536]` 返回（前一半干净 context 不需要预测不确定度）。
- 紧接着 [`compute_patch_mse_residual`](../../ar_flowmap/models/uncertainty_head.py#L114) 把速度残差平方 `(v_pred - target_v)^2` 按 $2\times 2$ 空间 patch 重排并沿通道和 $2\times 2$ 求均值，得到每个 patch 的标量残差 `e_p: [1, 21, 1560]`——这就是 [`UncertaintyHead`](../../ar_flowmap/models/uncertainty_head.py#L17) 要拟合的监督信号。

### Step 0.3：顺着钻进 `UncertaintyHead.forward` 和高斯 NLL 损失
拿到了输入 `block_feat` 和监督 `e_p`，主循环的下一行立刻调用 `head_ddp` 算预测并更新权重（[`train_uncertainty.py:457-464`](../../ar_flowmap/trainers/train_uncertainty.py#L457)）：

```python
optimizer.zero_grad(set_to_none=True)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    u_hat = head_ddp(block_feat, num_frames=f, sigma=sig_bf)   # 预测每个 patch 的对数不确定度 [1, 21, 1560]
loss = uncertainty_nll_loss(u_hat, e_p)                        # 0.5 * (e_p * exp(-u_hat) + u_hat)
loss.backward()
torch.nn.utils.clip_grad_norm_(head_ddp.parameters(), 1.0)
optimizer.step()
lr_sched.step()
```

钻进 [`UncertaintyHead.forward`](../../ar_flowmap/models/uncertainty_head.py#L72)（第 72-111 行）看它是怎么从 `block_feat` 算出 `u_hat` 的：

```python
def forward(self, block_feat, num_frames, sigma=None):
    b, total_tokens, d = block_feat.shape                      # [1, 21*1560, 1536]
    n_p = total_tokens // num_frames                           # 1560 (每帧 30x52 个 patch)

    # 把帧维并进 batch 维：只在单帧内部 1560 个 patch 间做自注意力，不跨帧混淆 (frame-local Transformer)
    x = block_feat.detach().to(dtype=self.q.weight.dtype).reshape(b * num_frames, n_p, d)

    # 注入噪声水平 sigma 的 AdaLN 调制（因为 e_p ~ 1/t^2 随噪声级剧烈变化，头必须知道当前 t）
    sigma_bf = sigma.unsqueeze(1).expand(b, num_frames) if sigma.ndim == 1 else sigma
    t_scaled = sigma_bf.reshape(b * num_frames).to(device=x.device, dtype=torch.float32) * 1000.0
    t_emb = sinusoidal_embedding_1d(self.freq_dim, t_scaled).to(dtype=x.dtype)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        self.modulation + self.time_mlp(t_emb).view(b * num_frames, 6, d)
    ).chunk(6, dim=1)
    h = self.norm1(x) * (1.0 + scale_msa) + shift_msa

    # 标准 12-head QK-Norm 自注意力 + FFN + 线性投影到 1 维标量
    q = self.norm_q(self.q(h)).view(b * num_frames, n_p, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.norm_k(self.k(h)).view(b * num_frames, n_p, self.num_heads, self.head_dim).transpose(1, 2)
    v = self.v(h).view(b * num_frames, n_p, self.num_heads, self.head_dim).transpose(1, 2)
    attn_out = self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b * num_frames, n_p, d))

    x = x + attn_out * gate_msa
    x = x + self.ffn(self.norm2(x) * (1.0 + scale_mlp) + shift_mlp) * gate_mlp
    u_hat = self.out_proj(self.out_norm(x)).squeeze(-1).float()    # [B*F, 1560]
    return u_hat.view(b, num_frames, n_p)                          # [B, F, 1560]
```

**为什么要这么设计？**
- 损失 [`uncertainty_nll_loss`](../../ar_flowmap/models/uncertainty_head.py#L128) 计算 `0.5 * (e_p * exp(-u_hat) + u_hat)`，对 `u_hat` 求导令其为零，理论最优解正好是 $\hat{u}_p^* = \log \mathbb{E}[e_p \mid x_t^i, x_0^{<i}]$，也就是对数方差。`out_proj` 零初始化保证了第 1 步 `exp(-u_hat) = 1`，训练极稳；输入端 `.to(dtype=self.q.weight.dtype)` 保证了后续无论训练（fp32）还是蒸馏推理（bf16）都不会出现精度报错。

### Step 0.4：训完 300 步为什么不能直接拿 `u_hat` 去用？——紧接着跑 64-bin 标定
300 步训完后，程序先把原始权重存成 [`uncertainty_head_raw.pt`](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head_raw.pt)（防止后面出错白训），然后立刻调用 [`calibrate_normalizer_64bins`](../../ar_flowmap/trainers/train_uncertainty.py#L76)。

**为什么必须做这一步标定？**
因为 `u_hat` 是**对数均方残差**，实际值全是负数（chunk 0 大约 `-2.35`，chunk 1..6 有历史锁背景掉到 `-3.85`，而且随噪声级 $t$ 变化极大），根本没法直接当成 $\ge 0$ 的软跳跃权重 $u_p$！论文附录 C.3 的做法是：先做 $3\times 3$ 空间平滑得 $\tilde{u}_p$，再按每个 chunk 和噪声级做 z-score 标准化，映射到以 `0.5` 为中心、仅下截断于 `0` 的权重空间。

标定代码非常直接（[`train_uncertainty.py:93-148`](../../ar_flowmap/trainers/train_uncertainty.py#L93)）：

```python
# 在 shift=6 的 64 个噪声档位上，统计每个 (chunk 0..6, bin 0..63) 的全局均值和标准差
noise_grid = warp_t(torch.linspace(0.01, 1.0, 64, device=device), shift=shift)
for idx in my_indices:                                    # 64 条干净视频分摊到 8 张卡（每卡 8 条）
    ...
    for b_idx in bin_list:                                # 轮询覆盖全部 64 个噪声档位
        sig = noise_grid[b_idx]
        noisy_vid = (1.0 - sig) * clean_vid + sig * eps
        _, block_feat = teacher.forward_teacher_forcing_packed(noisy_vid, clean_vid, sig.expand(1, 21), pos_emb, return_block_idx=10)
        u_hat = head(block_feat, num_frames=21, sigma=sig.expand(1, 21))
        u_tilde = smooth_uncertainty_3x3(u_hat)           # 3x3 空间均值池化
        for c in range(7):
            vals = u_tilde[0, c*3 : (c+1)*3].double()
            sum_val[c, b_idx] += vals.sum(); sum_sq[c, b_idx] += vals.pow(2).sum(); count[c, b_idx] += vals.numel()

dist.all_reduce(sum_val); dist.all_reduce(sum_sq); dist.all_reduce(count)
mu  = (sum_val / count).float()                           # [7, 64]
std = (sum_sq / count - mu.double().pow(2)).clamp(min=1e-8).sqrt().float()  # [7, 64]
```

这里有一个**实测踩出的关键细节**写在 [`smooth_uncertainty_3x3`](../../ar_flowmap/models/uncertainty_head.py#L139)（第 139-147 行）里：
```python
def smooth_uncertainty_3x3(u_hat, hp=30, wp=52):
    grid = u_hat.float().view(b * f, 1, hp, wp)
    # 必须传 count_include_pad=False！
    return F.avg_pool2d(grid, kernel_size=3, stride=1, padding=1, count_include_pad=False).view(b, f, n_p)
```
如果用默认的 `count_include_pad=True`，PyTorch 会在图像四边补 `0.0` 再除以 9；由于 `u_hat` 是负数（`-3.8`），跟 `0.0` 平均反而会让四边数值变大，在热力图上烧出一圈虚假的“红边框”。关掉 `count_include_pad` 后红框立刻消失。

标定完后，程序把 `head_state_dict` 和 `normalizer_stats`（`noise_grid [64], mu [7,64], std [7,64]`）一起存进 [**`uncertainty_head.pt`**](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt)，Stage 0 至此结束。

---

# 前置知识：我们用到的 $\pi$-Flow 核心知识点（从零讲透）

马上进入 Stage 1 之前，我们先花 5 分钟把本项目里**真正用到**的 $\pi$-Flow（Policy-based FlowMap Distillation）全部核心概念一次讲透。读完这一节，后面 Stage 1 / Stage 2 / 推理里的每一行 $\pi$-Flow 代码都能一眼看懂。

## 1. 一句话理解：$\pi$-Flow 到底在干什么？

普通 Flow Matching 模型（如 50 步推理的 Wan2.1）每走一小步都要跑一次沉重的 1.3B DiT 主干，问它：“我现在在 $(x_s, s)$，**此时此刻**的瞬时速度 $v(x_s, s)$ 是多少？”——因为真实去噪轨迹是**弯的**，如果硬把它压成 4 步、每步走直线，一步就会偏出轨道。

**传统 FlowMap 蒸馏（Consistency Model / MeanFlow / Shortcut）**的做法是让网络直接预测 $s \to t$ 的平均速度，但这通常要对时间求雅可比向量积（**JVP**，二阶导），显存贵且和 FlashAttention / 梯度检查点严重冲突。

**$\pi$-Flow 换了一个绝妙的思路（Policy / 策略视角）**：
> 既然跑一次 1.3B 主干那么贵，那就**别只让它吐出当前 1 个瞬时速度，而是让它一次吐出一整张“未来各段路的规划表（轻量速度策略 $\pi_\theta$）”**！
> - 跑 **1 次**重主干，拿到这张规划表；
> - 接下来**不再跑主干**，沿着规划表做毫秒级闭式积分，直接顺着弯路滑行一大段 $s \to t$；
> - **完全不需要 JVP**，训练损失退化成最朴素的一行 MSE！

```text
普通扩散 1 次主干前向:   (x_s, s) ──▶ [1.3B DiT] ──▶ 仅 1 个瞬时速度 v(x_s, s)（走远了就偏）

π-Flow  1 次主干前向:   (x_s, s) ──▶ [1.3B DiT] ──▶ 1 组轻量策略表 [v_0, v_1, ..., v_127]
                                                        │
                                                        ▼  (零主干开销，单次矩阵融合闭式积分)
                                                   顺着弯路连续滑行到任意更干净时刻 t < s !
```

---

## 2. 本项目如何参数化这个“策略”？（PDD 式 $K=128$ 离散分段常数速度头）

$\pi$-Flow 框架允许不同形式的轻量策略，本论文及我们代码采用的是 **PDD 风格的 $K = 128$ 离散分段常数速度头**（[`DiscreteVelocityHead`](../../ar_flowmap/models/piflow_policy.py#L16)），原因就两个：**几乎不增参数**、且**能从预训练教师精确无损初始化**。

### (1) 把噪声轴 $[0, 1]$ 切成 $K = 128$ 个固定小区间（[`make_shifted_grid`](../../ar_flowmap/utils/sdpa_patch.py#L148)）
- 先取 $K+1 = 129$ 个均匀节点 $u_k = k / 128 \;(k = 0, 1, \dots, 128)$；
- 通过 Wan2.1 的 `shift = 6.0` 时间偏移公式映射成实际噪声格点：
  $$\tau_k = \frac{6 \, u_k}{1 + 5 \, u_k}, \qquad 0 = \tau_0 < \tau_1 < \dots < \tau_{128} = 1$$
  高噪声区（接近 1）格点更密、低噪声区（接近 0）格点较疏。
- 编号为 $j \in \{0, 1, \dots, 127\}$ 的第 $j$ 个区间就是 $[\tau_j, \tau_{j+1}]$，其时间宽度为 $\Delta\tau_j = \tau_{j+1} - \tau_j$（代码里的 `self.taus` 和 `self.dt`，见 [`piflow_policy.py:56-58`](../../ar_flowmap/models/piflow_policy.py#L56)）。

### (2) 把原教师最后一个线性层复制扩展成 128 份
- 原版 Wan2.1 跑完 30 层 Transformer 后，会输出头前特征 `h_mod`（形状 `[B, 4680, 1536]`），然后只过 **1 个**线性层 `CausalHead.head: Linear(1536 -> 64)`，再 unpatchify 回 `[B, 3, 16, 60, 104]`。
- [`DiscreteVelocityHead`](../../ar_flowmap/models/piflow_policy.py#L16) 保留前面全部 30 层 DiT 主干不动，**只把最后一个线性层扩成 $K = 128$ 份**：
  - `self.weight`: `[128, 64, 1536]`
  - `self.bias`: `[128, 64]`
  - 多出来的参数仅 **12.6M**（不到 1.3B 模型的 1%！）。
- **精确拷贝初始化**（[`from_causal_head`](../../ar_flowmap/models/piflow_policy.py#L61)）：把教师原有的 `[64, 1536]` 权重直接复制 128 份填进去。于是第 0 步时，不论查哪个区间 $j$，策略输出都等于原教师的预测，从零震荡起步。

---

## 3. 拿到策略后，如何从 $x_s$ 一步滑行到 $x_t$？（闭式积分 + 单矩阵融合）

假设当前我们站在高噪声格点 $b$（对应噪声水平 $s = \tau_b$），状态是 $x_{\tau_b}$。跑完 **1 次**主干拿到头前特征 `h_mod` 后，对于任意更干净的区间 $m < b$，策略在这个小区间内的常速度就是：
$$\pi_\theta(m \mid x_{\tau_b}, \tau_b) = \text{unpatchify}\!\big(h_{\text{mod}} W_m^\top + b_m\big)$$

因为在我们的流匹配约定中 $x_t = (1 - t) x_0 + t \epsilon$，速度指向噪声增加方向（$\frac{dx}{dt} = v$），所以从高噪声 $\tau_b$ **去噪**滑行到低噪声 $\tau_a$（$a < b$）需要**减去**路径积分：
$$\hat{x}_{\tau_a} \;=\; x_{\tau_b} \;-\; \underbrace{\sum_{m=a}^{b-1} \Delta\tau_m \,\pi_\theta(m \mid x_{\tau_b}, \tau_b)}_{\Delta x}$$

### 关键加速技巧：线性分配律（[`integrate_delta_x`](../../ar_flowmap/models/piflow_policy.py#L133)）
如果真用 `for` 循环把 32 或 64 个区间的 `[B, 4680, 64]` 全部算出来再加权求和，显存和带宽会被放大几十倍。注意所有区间的线性投影共享同一个 `h_mod`：
$$\sum_{m=0}^{127} \alpha_m (h_{\text{mod}} W_m^\top + b_m) \;=\; h_{\text{mod}} \Big(\underbrace{\sum_{m=0}^{127} \alpha_m W_m}_{W_{\text{eff}}}\Big)^\top + \underbrace{\sum_{m=0}^{127} \alpha_m b_m}_{b_{\text{eff}}}$$
所以代码先用极轻量的 `einsum` 把 128 个权重按每个样本的积分权重 $\alpha_m$ 融合成 **1 个有效线性层** `(w_eff, b_eff)`，然后只做 **1 次 `torch.bmm`** 就精确算出了整段多区间积分位移 $\Delta x$！

### 代码里 `end_fraction` 的 3 种用法（一眼分清）
当起点是格点 $b$（`start_idx`）、目标区间是第 $j$ 段 $[\tau_j, \tau_{j+1}]$（`end_idx`，满足 $0 \le j < b \le 128$）时，途经的完整区间是 $m \in \{j+1, \dots, b-1\}$，而落在目标区间 $j$ 内部的停靠位置由 `end_fraction` 控制：

| `end_fraction` | 积分停靠的时刻 $t$ | 用在哪里 |
| :--- | :--- | :--- |
| **`1.0`** | 完整走完区间 $j$，停在左端点 $\tau_j$ | **4-NFE 推理** & **Stage 2 Rollout**（如 $128 \to 96 \to 64 \to 32 \to 0$） |
| **`0.5`**（训练默认） | 走到区间 $j$ 的**正中点** $t_{\text{mid}} = \frac{1}{2}(\tau_j + \tau_{j+1})$ | **训练时求 $\hat{x}_t$ 去问教师**（二阶中点精度，且哪怕 $j=0$ 也有 $t_{\text{mid}} = 0.0226 > 0$，绝不触碰 $t=0$ 奇点） |
| **`0.0`** | 停在区间 $j$ 的右端点 $\tau_{j+1}$（当 $j = b-1$ 时位移为 0） | 纯欧拉左端点（代码里保留作消融选项 `"upper"`） |

---

## 4. 最核心：$\pi$-Flow 怎么训练？（论文 Eq. 4 策略模仿损失）

这是理解整个 Stage 1 / Stage 2 的钥匙。论文 Eq. (4) 的损失函数就这一行：
$$\mathcal{L}_{\pi\text{-Flow}}(\theta) \;=\; \mathbb{E}_{x_s, s, j}\!\left[\;\Big\|\,\underbrace{\pi_\theta(j \mid x_s, s)}_{\substack{\text{学生站在起点 }(x_s, s)\\\text{为未来第 } j \text{ 段规划的速度}\\\text{（带梯度，只经过 1 次学生前向）}}} \;-\; \underbrace{v^\star\!\big(\operatorname{sg}[\hat{x}_{t_{\text{mid}}}],\, t_{\text{mid}}\big)}_{\substack{\text{引导教师站在学生自己}\\\text{“开到的半路位置 }\hat{x}_{t_{\text{mid}}}\text{”}\\\text{给出的真实速度（无梯度）}}}\,\Big\|_2^2\;\right]$$

用一张轨迹图看懂它为什么既**不用 JVP**、又能学会**走弯路**：

```text
  起点 s = tau_b                                  目标区间 j 的中点 t_mid
       ● x_s  ═══════════(无梯度闭式积分 dx)═══════════▶  ○ sg[x_hat_t]
       │                                                   │
  学生 1 次前向 (带梯度)                              把引导教师叫到这里问：
  查第 j 个线性头得:                                  "站在这儿，真正该往哪走？"
  pi_pred = pi_theta(j | x_s, s)                      得真速度: v_star (无梯度)
       │                                                   │
       └───────────────  MSE(pi_pred, v_star)  ────────────┘
```

**为什么这样就能训出能大跨步的 4 步模型？**
1. **本质是模仿学习（Imitation Distillation）**：学生先站在起点 $(x_s, s)$，用自己**当前**的策略一路滑行到半路 $\hat{x}_{t_{\text{mid}}}$，然后让老师（引导教师 $v^\star$）在 $\hat{x}_{t_{\text{mid}}}$ 给出正确方向盘指令，再逼学生修改出发时规划表里第 $j$ 格的速度。
2. **由近及远自动拉直误差**：因为每次都会随机抽到从近到远的各种区间 $j$，靠近起点 $s$ 的区间会最先对齐教师 → 滑行出来的半路状态 $\hat{x}_{t_{\text{mid}}}$ 越来越贴近真实 ODE 轨迹 → 更远处的区间随后也被精准拉齐。
3. **为什么必须对 $\hat{x}_{t_{\text{mid}}}$ 加 `stop_gradient`（`.detach()`）？** 截断后，反向传播**不经过教师、也不经过积分路径**，只穿过起点那 1 次学生前向和第 $j$ 个线性头（[`predict_interval_velocity`](../../ar_flowmap/models/piflow_policy.py#L110)），彻底免去二阶导/JVP，显存与普通流匹配训练同一量级。

---

## 5. 代码里真正用到的 4 个关键设定

| 设定 | 具体数值 | 为什么要这么设？ | 代码位置 |
| :--- | :--- | :--- | :--- |
| **源状态数 $M$** | 每 chunk 选 **`M = 8`** 个起点：`[128, 112, 96, 80, 64, 48, 32, 16]` | 4-NFE 推理踩在 `{128, 96, 64, 32}`（步距 32），加插 4 个半步点 `{112, 80, 48, 16}`（步距 16）让策略整条轴平滑。**Stage 1** 直接给干净视频加噪造这 8 个点；**Stage 2** 在 4-NFE rollout 时顺手用 `integrate_delta_x` 跳半步免费抽出，**0 额外主干开销**。 | [`build_tf_source_states`](../../ar_flowmap/trainers/stage1_piflow.py#L123) / [`sample_chunk`](../../ar_flowmap/models/piflow_policy.py#L290) |
| **最大跳跃距离** | **`max_jump_intervals = 64`**（未偏移时间 $0.5$） | 目标区间 $j$ 只在 $[\max(0, b - 64),\, b - 1]$ 内均匀采样。4-NFE 每步只需跳 32 格，训练允许跳到 64 格既留足余量，又避免从 $s=1$ 直接跳到 $t \approx 0$ 导致方差过大。 | [`sample_source_and_target_indices`](../../ar_flowmap/losses/piflow_loss.py#L14) |
| **4-NFE 推理路线** | 固定 4 步：**`128 → 96 → 64 → 32 → 0`**（每步跨 32 格，**无 CFG**） | 每次在起点跑 1 次主干，融合接下来 32 个区间的头权重做 1 次 `bmm` 跳到下一个节点，4 次主干前向走完整个 chunk。 | [`sample_chunk`](../../ar_flowmap/models/piflow_policy.py#L261) |
| **与 DMD（Self-Forcing / Causal-Forcing）的本质差异** | **纯确定性 ODE 积分**（不重新加噪） | DMD 4 步每步预测 $x_0$ 后要重新加随机噪声再退回下一时刻，容易模式坍塌（多样性大幅下降）；$\pi$-Flow 直接沿 ODE 积分到底，保留了教师轨迹的多样性（且单步不依赖 CFG）。 | [`sample_piflow.py`](../../ar_flowmap/inference/sample_piflow.py#L76) 对比 |

---

## 6. 论文符号 ↔ 代码变量速查表

读后面 Stage 1 / Stage 2 代码时，随时回来对照这张表：

| 论文符号 | 含义 | 代码里的变量 / 函数 |
| :--- | :--- | :--- |
| $K = 128$ | 离散时间区间总数 | `num_intervals=128`（[`DiscreteVelocityHead`](../../ar_flowmap/models/piflow_policy.py#L16)） |
| $\tau_0 < \dots < \tau_{128}$ | `shift=6` 偏移后的 129 个噪声格点 | `taus`（[`make_shifted_grid`](../../ar_flowmap/utils/sdpa_patch.py#L148)） |
| $\Delta \tau_m = \tau_{m+1} - \tau_m$ | 第 $m$ 个区间宽度 | `self.dt`（[`piflow_policy.py:58`](../../ar_flowmap/models/piflow_policy.py#L58)） |
| $s = \tau_b, \; x_s$ | 源格点编号、源噪声水平、源潜变量 | `b_idx`, `sigma_s`, `x_s_sub`（[`piflow_loss.py:103-110`](../../ar_flowmap/losses/piflow_loss.py#L103)） |
| $j, \; t_{\text{mid}}$ | 随机采样的目标区间编号及其中点时刻 | `j_idx`, `sigma_t`（[`piflow_loss.py:104-139`](../../ar_flowmap/losses/piflow_loss.py#L104)） |
| $\pi_\theta(j \mid x_s, s)$ | 学生在起点为第 $j$ 段预测的速度（带梯度） | `pi_pred`（[`predict_interval_velocity`](../../ar_flowmap/models/piflow_policy.py#L110)） |
| $\operatorname{sg}[\hat{x}_{t_{\text{mid}}}]$ | 学生从 $s$ 闭式积分到 $t_{\text{mid}}$ 的截断中间态 | `x_t_hat = (x_s_sub - dx).detach()`（[`integrate_delta_x`](../../ar_flowmap/models/piflow_policy.py#L133)） |
| $v^\star(\operatorname{sg}[\hat{x}_t], t)$ | 引导教师（Motion-Aware + Stage 2 Anti-Drifting）目标速度 | `v_star`（[`predict_guided_chunk`](../../ar_flowmap/guidance/guided_teacher.py#L49)） |

有了这 6 点铺垫，现在顺着进入 Stage 1，每一行代码你都会觉得顺理成章。

---

# 第二阶段（Stage 1）：Teacher-Forcing $\pi$-Flow 蒸馏（64 updates）

现在我们手里有了 [`uncertainty_head.pt`](../../outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt)，敲下第二条训练命令：
```bash
torchrun --standalone --nproc_per_node=8 -m ar_flowmap.trainers.stage1_piflow \
  --config configs/p0_causal_forcing_piflow.yaml \
  --uncertainty_ckpt outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt
```
程序入口是 [`ar_flowmap/trainers/stage1_piflow.py:main()`](../../ar_flowmap/trainers/stage1_piflow.py#L139)。

### Step 1.1：搭建三个角色——冻结教师、引导封装器、以及 $K=128$ 策略学生
程序按顺序加载 3 个核心对象：
1. **冻结教师 `teacher`**：加载 [`ar_diffusion.pt`](../../assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt)（bf16，`requires_grad_(False)`），包在 [`CausalWanFlowWrapper`](../../ar_flowmap/models/causal_wan_hooks.py#L248) 里。
2. **统一引导教师 `guided_teacher`**：把 `teacher`、刚加载进来的 [`UncertaintyHead`](../../ar_flowmap/models/uncertainty_head.py#L17) 与 [`UncertaintyNormalizer`](../../ar_flowmap/models/uncertainty_head.py#L150) 装进 [`GuidedARTeacher`](../../ar_flowmap/guidance/guided_teacher.py#L14)（`w_scale=5.0`, `gamma_scale=1.0`，因为 Stage 1 是真实历史，还不开抗漂移）。
3. **待训练学生 `student`**：从同一份 [`ar_diffusion.pt`](../../assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt)（fp32 主权重）初始化主干，开启梯度检查点，然后交给 [**`PiFlowStudent`**](../../ar_flowmap/models/piflow_policy.py#L187) 改造输出头。

**为什么要改造输出头？** 普通扩散模型每次前向只预测当前时刻的 1 个瞬时速度；而 $\pi$-Flow（借鉴 PDD）要把 1 次昂贵的主干前向变成一段可执行的“速度策略”——它把噪声轴 $[0, 1]$ 切成 $K=128$ 个固定小区间（[`make_shifted_grid`](../../ar_flowmap/utils/sdpa_patch.py#L148)），一次前向就能给出任意区间的速度。具体怎么改？看 [`DiscreteVelocityHead.from_causal_head`](../../ar_flowmap/models/piflow_policy.py#L61)（第 61-82 行）：

```python
@classmethod
def from_causal_head(cls, causal_head, num_intervals=128, shift=6.0):
    new_head = cls(dim=causal_head.dim, out_dim=causal_head.out_dim,
                   patch_size=causal_head.patch_size, num_intervals=num_intervals, shift=shift)
    with torch.no_grad():
        new_head.modulation.copy_(causal_head.modulation)
        w = causal_head.head.weight.detach()          # 原教师最终线性层 [64, 1536]
        b = causal_head.head.bias.detach()            # [64]
        new_head.weight.copy_(w.unsqueeze(0).expand(128, -1, -1))  # 复制 128 份 -> [128, 64, 1536]
        new_head.bias.copy_(b.unsqueeze(0).expand(128, -1))        # 复制 128 份 -> [128, 64]
    return new_head
```
同时 [`PiFlowStudent.__init__`](../../ar_flowmap/models/piflow_policy.py#L190) 把原 `backbone.model.head` 全部 `requires_grad_(False)`（否则 DDP 看到旧头没参与计算会报 unused parameters）。这样在训练第 0 步，128 个区间头的初始预测与教师完全一致，起步极稳。

### Step 1.2：进入 64 步更新循环——为什么先缓存 3 套历史 KV？
源码：[`ar_flowmap/trainers/stage1_piflow.py:318-383`](../../ar_flowmap/trainers/stage1_piflow.py#L318)

每 1 次参数更新对应全局 `batch_size = 32`（8 卡 × `grad_accum = 4` × `micro_bs = 1`）：

```python
# M=8 个源网格点: [128, 112, 96, 80, 64, 48, 32, 16]（步距 16，刚好覆盖 4-NFE 节点与中点）
for update_idx in range(1, 65):
    optimizer.zero_grad(set_to_none=True)
    student_ddp.train()

    for ga in range(grad_accum):                                        # 每卡连续吃 4 条干净视频
        batch = next(it)
        clean_vid = batch["latent"].to(device, dtype=torch.float32)     # [1, 21, 16, 60, 104]
        pos_emb   = batch["prompt_embeds"].to(device, dtype=torch.bfloat16)

        # 关键优化：对这条视频，先把前 6 个 chunk (chunks 0..5) 的干净历史 K/V 一次性算好缓存！
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw_student.backbone.cache_clean_video_prefix(clean_vid, pos_emb, student_kv, student_ca, num_chunks_to_cache=6)
            teacher.cache_clean_video_prefix(clean_vid, pos_emb, teacher_kv_pos, teacher_ca_pos, num_chunks_to_cache=6)
            teacher.cache_clean_video_prefix(clean_vid, neg_embed, teacher_kv_neg, teacher_ca_neg, num_chunks_to_cache=6)

        # 逐个 chunk 算损失并立刻反传（释放当前 chunk 激活后再算下一个 chunk）
        backward_scale = 1.0 / (grad_accum * num_chunks)                # 1 / (4 * 7) = 1 / 28
        for c in range(7):
            clean_chunk = clean_vid[:, c*3 : (c+1)*3]                   # [1, 3, 16, 60, 104]
            # 对 chunk c，沿 [128, 112, ..., 16] 构造 M=8 个加噪源状态 x_b = (1 - tau_b)*x0 + tau_b*eps
            src_states = build_tf_source_states(clean_chunk, raw_student.taus, source_grid_indices)
            is_very_last = (ga == grad_accum - 1) and (c == 6)

            m = compute_piflow_chunk_loss(
                student=student_ddp, guided_teacher=guided_teacher,
                chunk_idx=c, source_states=src_states,
                pos_embeds=pos_emb, neg_embeds=neg_embed,
                student_kv=student_kv,
                student_ca=None,   # 务必传 None！下面解释为什么
                teacher_kv_pos=teacher_kv_pos, teacher_ca_pos=teacher_ca_pos,
                teacher_kv_neg=teacher_kv_neg, teacher_ca_neg=teacher_ca_neg,
                max_jump_intervals=64, target_eval_point="midpoint",
                state_micro_batch=4, backward_scale=backward_scale, sync_on_last=is_very_last,
            )
    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
    optimizer.step()
```

**这一步为什么要这么组织？**
1. **为什么要先调用 [`cache_clean_video_prefix`](../../ar_flowmap/models/causal_wan_hooks.py#L352)？** 因为接下来每个 chunk 都要用 [`build_tf_source_states`](../../ar_flowmap/trainers/stage1_piflow.py#L123) 构造 `M=8` 个源状态并分别查询，如果不把 chunks `0..5` 的历史提前算进 `student_kv` / `teacher_kv_pos` / `teacher_kv_neg`，同一段历史就会被白白重算 8 次！缓存一次后，后面 chunk `c` 只需要切片读取 `kv[:, :c*4680]`。
2. **为什么学生传 `student_ca=None`，教师却传 `teacher_ca_pos/neg`？** 因为 [`cache_clean_video_prefix`](../../ar_flowmap/models/causal_wan_hooks.py#L352) 是在 `torch.no_grad()` 下填的 cross-attention 缓存。冻结教师不需要梯度，复用 `teacher_ca` 可省文本投影算力；但**可训练学生若复用 detached 的 `student_ca`，`text_embedding` 和 `cross_attn.k/v` 就完全断梯度了**，DDP 会直接崩溃。所以学生训练前向必须传 `None`，现场带梯度算文本 K/V。
3. **为什么不把 7 个 chunk 的 loss 加起来再统一 `.backward()`？** 因为 7 个 chunk 的激活图同时留着必 OOM；而各 chunk 的历史 KV 都是 detached 的，分 chunk 调 `(loss / 28).backward()` 与合起来再 `.backward()` 梯度数学上**完全一致**，峰值显存直接降 7 倍。

### Step 1.3：钻进 [`compute_piflow_chunk_loss`](../../ar_flowmap/losses/piflow_loss.py#L45)——追踪 4 个源状态的完整生死
程序执行到 [`compute_piflow_chunk_loss`](../../ar_flowmap/losses/piflow_loss.py#L45)。它把 8 个源状态按 `state_micro_batch = 4` 分成 2 批，每批严格走完下面 **4 步闭环**（[`piflow_loss.py:95-171`](../../ar_flowmap/losses/piflow_loss.py#L95)）：

```python
for m0 in range(0, 8, 4):                                 # m0 = 0, 4（分两批，每批 4 个源状态）
    sub_states = source_states[m0 : m0 + 4]
    x_s_sub = torch.stack([st[1] for st in sub_states], dim=1).reshape(4, 3, 16, 60, 104)

    # (a) 给这 4 个源网格点 b 各自随机抽一个目标区间 j，保证跳跃 <= 64 格（即论文 max jump = 0.5）
    #     例：b=128 -> j ~ Uniform[64, 127]；b=32 -> j ~ Uniform[0, 31]
    b_idx, j_idx = sample_source_and_target_indices(b=1, source_grid_indices=[st[0] for st in sub_states], max_jump_intervals=64)
    sigma_s = taus[b_idx]                                 # [4] 源噪声水平 s

    # 只有整轮 56 次子反传里的最后一次才同步 DDP 梯度，前 55 次全部 no_sync() 本地累加！
    sync_ctx = nullcontext() if (not has_no_sync or (sync_on_last and is_last_sub)) else student.no_sync()
    with sync_ctx:
        # 严格只把前向放进 autocast，.backward() 放在外面！
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # (b) 学生可微前向：一次前向同时拿到“目标区间 j 的预测速度 pi_pred”和“头前特征 (x_tok, e_head)”
            pi_pred, x_tok, e_head, grid_sizes = student(
                noisy_chunk=x_s_sub, sigma=sigma_s, prompt_embeds=pos_embeds,
                kv_cache=student_kv, crossattn_cache=None,
                current_start_frame=c * 3, interval_idx=j_idx,
            )

            # (c) 论文 Eq.(4) 要求在“学生从 s 滚到 t 的中间态 sg[x_hat_t]”处问教师！
            #     这里完全不重新跑主干，直接复用刚算好的 (x_tok, e_head) 做无梯度闭式积分！
            with torch.no_grad():
                dx = student_mod.policy_head.integrate_delta_x(
                    x_tok.detach(), e_head.detach(), grid_sizes,
                    start_idx=b_idx, end_idx=j_idx, end_fraction=0.5,       # 停在目标区间 j 中点
                )
                x_t_hat = (x_s_sub.float() - dx).detach()                   # [4, 3, 16, 60, 104]
                sigma_t = 0.5 * (taus[j_idx] + taus[j_idx + 1])             # 区间 j 中点时刻（永远 > 0）

                # (d) 在 (x_t_hat, sigma_t) 处查询引导教师 v* [论文 Eq.(2)]
                teacher_out = guided_teacher.predict_guided_chunk(
                    noisy_chunk=x_t_hat, sigma=sigma_t, chunk_idx=c,
                    pos_embeds=pos_embeds, neg_embeds=neg_embeds,
                    kv_cache_pos=teacher_kv_pos, ca_cache_pos=teacher_ca_pos,
                    kv_cache_neg=teacher_kv_neg, ca_cache_neg=teacher_ca_neg,
                    drift_model=drift_model, kv_cache_drift=drift_kv, ca_cache_drift=drift_ca,
                    return_components=True,
                )
                v_star = teacher_out["v_star"].detach()

        # 退出 autocast，在 FP32 下算论文 Eq.(4) MSE 损失并立刻反传！
        sub_loss = F.mse_loss(pi_pred.float(), v_star.float())
        (sub_loss * (backward_scale * 0.5)).backward()
```

看上面的 `(b) → (c) → (d)`（其中 `(a)` 的 [`sample_source_and_target_indices`](../../ar_flowmap/losses/piflow_loss.py#L14) 只做区间随机抽样），有三个关键子调用最值得钻进去看清楚：

#### 钻入子调用 (b)：`student(...)` 里面为什么能把 `batch=1` 的历史广播给 `batch=4`？
[`PiFlowStudent.forward`](../../ar_flowmap/models/piflow_policy.py#L236) 会调用 [`CausalWanFlowWrapper.forward_chunk_readonly_kv`](../../ar_flowmap/models/causal_wan_hooks.py#L379)，每一层自注意力走的是 [`_self_attn_readonly_kv`](../../ar_flowmap/models/causal_wan_hooks.py#L164)（核心片段 [`causal_wan_hooks.py:184-200`](../../ar_flowmap/models/causal_wan_hooks.py#L184)）：

```python
if history_len > 0:
    hist_k = kv_cache_layer["k"][:, hist_start:history_len].to(v.dtype)       # [1, c*4680, 12, 128]
    hist_v = kv_cache_layer["v"][:, hist_start:history_len].to(v.dtype)
    if hist_k.shape[0] != b:                                                  # 1 != 4 -> 广播 4 份！
        hist_k = hist_k.repeat_interleave(b // hist_k.shape[0], dim=0)        # [4, c*4680, 12, 128]
        hist_v = hist_v.repeat_interleave(b // hist_v.shape[0], dim=0)
    full_k = torch.cat([hist_k, roped_k], dim=1)                              # [4, (c+1)*4680, 12, 128]
    full_v = torch.cat([hist_v, v], dim=1)
out = wan_attention(roped_q, full_k, full_v)   # 内部走 Hopper cuDNN FA3 (sdpa_patch.py:78-90)！
```
- 这里的 `wan_attention` 被 [`sdpa_patch.py:78-90`](../../ar_flowmap/utils/sdpa_patch.py#L78) 替换成了独占 `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)` 的 Hopper cuDNN FA3 内核（比 PyTorch 默认 FA2 快 2×）。
- 因为**绝不原地改写 `kv_cache_layer`**，所以开启 `torch.utils.checkpoint(..., use_reentrant=False)` 也不会触发 PyTorch 原地修改报错。
- 跑完 30 层后，由于传入了 `return_pre_head=True`，拿到 `(x_tok, e_head, grid_sizes)`，再用 [`DiscreteVelocityHead.predict_interval_velocity`](../../ar_flowmap/models/piflow_policy.py#L110) 从 `[128, 64, 1536]` 里按 `j_idx` 挑出这 4 个样本各自对应的线性头，一次 `bmm` 算出带梯度的 `pi_pred`。

#### 钻入子调用 (c)：[`integrate_delta_x`](../../ar_flowmap/models/piflow_policy.py#L133) 怎么做到不跑 128 次投影就完成闭式积分？
源码：[`ar_flowmap/models/piflow_policy.py:160-184`](../../ar_flowmap/models/piflow_policy.py#L160)

```python
h_mod = self._modulate(x_tok, e_head)                                  # [4, 4680, 1536]
# 构造 [4, 128] 积分权重矩阵：区间 (j, b) 内取完整步长 dt_m；区间 j 本身乘 end_fraction=0.5（停在中点）
k_arange = torch.arange(128, device=device).unsqueeze(0)
weights = ((k_arange > e_col) & (k_arange < s_col)).float() * self.dt.unsqueeze(0)
if end_fraction > 0.0:
    weights = weights + (end_fraction * (k_arange == e_col).float()) * self.dt.unsqueeze(0)

# 线性代数核心优化：先把 128 个输出头权重按 weights 融合成每样本 1 个 [64, 1536] 矩阵！
w_eff = torch.einsum("bk,kpd->bpd", weights, self.weight.float()).to(dtype=h_mod.dtype)
b_eff = torch.einsum("bk,kp->bp",   weights, self.bias.float()).to(dtype=h_mod.dtype)

# 仅需 1 次 bmm 就算出整个多区间闭式积分位移 dx，省 128 倍显存！
proj = torch.bmm(h_mod, w_eff.transpose(1, 2)) + b_eff.unsqueeze(1)
return self._unpatchify(proj, grid_sizes).float()                      # [4, 3, 16, 60, 104]
```
- **为什么用中点 `end_fraction=0.5`？** 一方面中点公式是二阶精度，另一方面哪怕目标区间抽到最干净的 `j=0`（$[\tau_0, \tau_1] = [0, 0.045]$），中点 `sigma_t = 0.0226` 仍然严格大于 0，绝不会在 `t=0` 处去问教师。

#### 钻入子调用 (d)：[`GuidedARTeacher.predict_guided_chunk`](../../ar_flowmap/guidance/guided_teacher.py#L49) 如何把 Stage 0 的 Uncertainty Head 用起来？
源码：[`ar_flowmap/guidance/guided_teacher.py:88-155`](../../ar_flowmap/guidance/guided_teacher.py#L88)

```python
# 1. 正向分支 v_phi：用 pos_embeds 跑冻结教师，并顺手截获第 10 层特征 block_feat
v_pos, block_feat = self.teacher.forward_chunk_readonly_kv(
    noisy_chunk=x_t_hat, sigma=sigma_t, prompt_embeds=pos_embeds,
    kv_cache=kv_cache_pos, crossattn_cache=ca_cache_pos,
    current_start_frame=c * 3, return_block_idx=10,
)
v_star = v_pos.float()

# 2. Motion-Aware 负向分支 v_phi^-（把 Stage 0 产出的 uncertainty_head + normalizer 串进来！）
u_hat  = self.uncertainty_head(block_feat, num_frames=3, sigma=sigma_t)               # [4, 3, 1560]
skip_u = self.uncertainty_normalizer.compute_skip_weights(u_hat, chunk_idx, sigma_t)  # [4, 4680, 1]
#    ↑ 内部执行：3x3 池化(count_include_pad=False) -> 64-bin 线性插值 -> max(0, 0.5 + 0.5*z)

v_neg = self.teacher.forward_chunk_readonly_kv(
    noisy_chunk=x_t_hat, sigma=sigma_t, prompt_embeds=neg_embeds,
    kv_cache=kv_cache_neg, crossattn_cache=ca_cache_neg,
    current_start_frame=c * 3,
    soft_skip_block_idx=10, soft_skip_weight=skip_u,                                  # 在 block 10 执行 Eq.(1)！
)
v_star = v_star + (w - 1.0) * (v_pos.float() - v_neg.float())                         # w=5 -> +4*(v_pos - v_neg)

# 3. Anti-Drifting 分支（Stage 1 里 drift_model=None 且 gamma=1，自动跳过；Stage 2 才激活！）
if drift_model is not None and gamma != 1.0 and chunk_idx > 0:
    ...
```
其中 `compute_skip_weights` 见 [`uncertainty_head.py:218-239`](../../ar_flowmap/models/uncertainty_head.py#L218)；在 `v_neg` 跑到 block 10 时，[`forward_chunk_readonly_kv`](../../ar_flowmap/models/causal_wan_hooks.py#L439)（第 439-443 行）执行的那 3 行代码就是论文 **Eq. (1)**：
```python
if z_skip is not None and soft_skip_weight is not None:
    u = soft_skip_weight.to(device=x_tok.device, dtype=x_tok.dtype)
    x_tok = x_tok + u * (z_skip - x_tok)       # u=0 退化为纯 CFG；u 大则跳过 block 10 施加更强 SLG
```

#### 退出 [`compute_piflow_chunk_loss`](../../ar_flowmap/losses/piflow_loss.py#L45) 的最后一个关键点：为什么 `.backward()` 必须写在 `autocast` 外面？
因为 PyTorch 的 `use_reentrant=False` 梯度检查点会记录前向时的中间张量元信息；如果 `.backward()` 还留在 `with torch.amp.autocast(...)` 里面，重算阶段的权重缓存策略会和前向不一致，直接触发 `CheckpointError: saved metadata != recomputed metadata`。把 `F.mse_loss(...).backward()` 移到 `autocast` 块外面后彻底根治。

循环跑完 **64 次更新**后，程序把学生权重保存为 [**`stage1_final.pt`**](../../outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt)，Stage 1 结束。

---

# 第三阶段（Stage 2）：Self-Forcing + 在线 Anti-Drifting Guidance（64 updates）

**为什么 Stage 1 结束还不够？** 因为 Stage 1 喂给学生的历史全都是真实干净视频 `clean_vid`。真正推理时，学生生成的每个 chunk 都会带着微小误差塞回 KV-Cache，误差会滚雪球（我们在 Stage 1 第 5 秒和 30 秒对比视频里都肉眼看到了这种漂移）。

现在敲下第三条训练命令：
```bash
torchrun --standalone --nproc_per_node=8 -m ar_flowmap.trainers.stage2_piflow \
  --config configs/p0_causal_forcing_piflow.yaml \
  --stage1_ckpt outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt \
  --uncertainty_ckpt outputs/p0_causal_forcing_piflow/stage0_uncertainty_b10/uncertainty_head.pt
```
程序入口是 [`ar_flowmap/trainers/stage2_piflow.py:main()`](../../ar_flowmap/trainers/stage2_piflow.py#L135)。

### Step 2.1：Stage 2 初始化相对 Stage 1 发生了哪 4 个变化？
源码：[`ar_flowmap/trainers/stage2_piflow.py:205-341`](../../ar_flowmap/trainers/stage2_piflow.py#L205)

1. **不再读真实视频数据**：改用 [`PromptListDataset`](../../ar_flowmap/utils/data.py#L118) 读 24.8 万条文本提示词 [`vidprom_filtered_extended.txt`](../../assets/prompts/vidprom_filtered_extended.txt)，因此需要加载 `umT5-XXL`（~11.4 GB，[`load_wan_text_encoder`](../../ar_flowmap/utils/data.py#L136)）。为了不撑爆 80 GB 显存，`umT5-XXL` **常驻 CPU**，每步只在顶部通过 [`batch_encode_on_gpu`](../../ar_flowmap/trainers/stage2_piflow.py#L211) 短暂搬上 GPU 编完本步所需的 20 条 prompt（耗时 ~0.3 s）就立刻搬回 CPU。
2. **Student 从 [`stage1_final.pt`](../../outputs/p0_causal_forcing_piflow/stage1_tf_motion_aware/stage1_final.pt) 热启动**：学习率从 `1e-5` 降到 `2e-6`，Adam $\beta$ 改为 `(0.0, 0.999)`（完全对齐论文附录 C.5）。
3. **新增在线 Drift Model $v_\psi$**：从原始 AR Teacher [`ar_diffusion.pt`](../../assets/checkpoints/causal_forcing/chunkwise/ar_diffusion.pt) 复制初始化（FP32 主权重 + DDP），学习率设为 `2e-6 / n = 4e-7`（$n = 5$）。第 1 步刚启动时 $v_\psi \equiv v_\phi$，所以抗漂移项 $v_\phi - v_\psi = 0$，引导力会自动平滑爬坡。
4. **双优化器改用 `ZeroRedundancyOptimizer`（ZeRO-1）+ 缩紧 KV 缓存**：因为此时 GPU 上同时有两个 1.3B 可训练模型（Student + Drift），普通 Adam 的优化器状态会吃掉 21 GB/卡；ZeRO-1 把它分片到 8 卡后每卡仅占 2.7 GB。同时 4 套 KV-Cache（[`allocate_kv_cache`](../../ar_flowmap/models/causal_wan_hooks.py#L112)）精确分配 18 潜帧（`28,080` tokens），最终将单卡峰值显存稳控在 **62.5 GB / 79.4 GB**。

### Step 2.2：进入主循环——Phase A（学生自回归 Rollout + 更新 Student 1 步）
源码：[`ar_flowmap/trainers/stage2_piflow.py:346-445`](../../ar_flowmap/trainers/stage2_piflow.py#L346)

每一步更新的开头，程序先一次性编码完本步需要的全部 20 条 prompt（4 条给 Phase A，16 条给 Phase B 的 4 轮新 rollout）并卸载 `umT5`（[`stage2_piflow.py:350-356`](../../ar_flowmap/trainers/stage2_piflow.py#L350)）：

```python
step_prompts = [next(prompt_gen) for _ in range(grad_accum * (1 + 4))]  # 4 * 5 = 20 条
step_embeds_cpu = batch_encode_on_gpu(step_prompts)                     # 编完立刻把 umT5 迁回 CPU
phase_a_embeds, phase_b_embeds = step_embeds_cpu[:4], step_embeds_cpu[4:]
```

接下来进入 **Phase A**：没有真实视频了，**历史和 8 个源状态从哪来？** 答案是让学生自己用真实的 4-NFE 采样器从纯噪声一路自回归滚出来（[`stage2_piflow.py:369-389`](../../ar_flowmap/trainers/stage2_piflow.py#L369)）：

```python
reused_rollouts = []
for ga in range(grad_accum):                                            # 4 次梯度累积
    pos_emb   = phase_a_embeds[ga].to(device, dtype=torch.bfloat16)
    noise_vid = torch.randn((1, 21, 16, 60, 104), device=device)

    # 1. 4-NFE 自回归 rollout -> 同时拿到学生生成的漂移视频 x_hat_0 和每 chunk 的 8 个源状态！
    raw_student.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_hat_0, all_source_states = raw_student.sample_video(
            noise_video=noise_vid, prompt_embeds=pos_emb,
            kv_cache=student_kv, crossattn_cache=student_ca,
            num_steps=4, chunk_frames=3,
            return_trajectory_states=True, num_source_states=8,
        )
    raw_student.train()
    # 先存一份到 CPU，紧接着的 Phase B 第 1 步要直接复用这批 rollout！
    reused_rollouts.append((x_hat_0.detach().cpu(), pos_emb.detach().cpu()))
```

**顺着钻进 [`PiFlowStudent.sample_video`](../../ar_flowmap/models/piflow_policy.py#L333) → [`PiFlowStudent.sample_chunk`](../../ar_flowmap/models/piflow_policy.py#L261)**：
[`sample_video`](../../ar_flowmap/models/piflow_policy.py#L333) 按 `c = 0..6` 逐 chunk 调用 [`sample_chunk`](../../ar_flowmap/models/piflow_policy.py#L261)，每算完一个干净块 `x0_chunk` 就立刻通过 [`cache_clean_chunk`](../../ar_flowmap/models/causal_wan_hooks.py#L319) 写进 `student_kv` 供下一个 chunk 看。而 [`sample_chunk`](../../ar_flowmap/models/piflow_policy.py#L290)（第 290-325 行）里面藏着一个非常巧妙的**零额外开销提取 $M=8$ 源状态**实现：

```python
# 4-NFE 采样步距 step_stride=32 (128 -> 96 -> 64 -> 32 -> 0)；源状态步距 sub_stride=16
for s_idx in range(4):
    grid_b = 128 - s_idx * 32                           # 主采样节点: 128, 96, 64, 32
    grid_a = grid_b - 32                                # 目标节点:    96, 64, 32,  0
    states.append((grid_b, x.clone()))                  # 记录主节点 {128, 96, 64, 32}

    # 1 次主干前向得到头前特征 (x_tok, e_head)
    x_tok, e_head, grid_sizes = self.forward_pre_head_chunk(x, self.taus[grid_b].expand(b), ...)

    # 直接复用 (x_tok, e_head)，用 integrate_delta_x 跳半步 (16 格) -> 免费抽出 {112, 80, 48, 16}！
    sub_b = grid_b - 16
    while sub_b > grid_a:
        dx_sub = self.policy_head.integrate_delta_x(x_tok, e_head, grid_sizes, grid_b, sub_b, end_fraction=1.0)
        states.append((sub_b, (x - dx_sub).clone()))
        sub_b -= 16

    # 跳完整 32 格推进到下一个 4-NFE 节点
    dx = self.policy_head.integrate_delta_x(x_tok, e_head, grid_sizes, grid_b, grid_a, end_fraction=1.0)
    x = x - dx
```
这样既保证了生成的历史 `x_hat_0` **100% 是测试时真实的 4-NFE 分布**，又没多花哪怕 1 次 DiT 前向就凑齐了 8 个 on-policy 源状态！

带着 `(x_hat_0, all_source_states)` 回到 [`stage2_piflow.py:390-444`](../../ar_flowmap/trainers/stage2_piflow.py#L390)，接下来的流程和 Stage 1 完全同构，唯一变化是**把历史换成 `x_hat_0` 并把 `drift_raw` 接进 [`GuidedARTeacher`](../../ar_flowmap/guidance/guided_teacher.py#L14)**：

```python
    # 2. 用学生自己的漂移视频 x_hat_0 (chunks 0..5) 填满全部 4 套历史 KV-Cache！
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        raw_student.backbone.cache_clean_video_prefix(x_hat_0, pos_emb, student_kv, student_ca, num_chunks_to_cache=6)
        teacher.cache_clean_video_prefix(x_hat_0, pos_emb, teacher_kv_pos, teacher_ca_pos, num_chunks_to_cache=6)
        teacher.cache_clean_video_prefix(x_hat_0, neg_embed, teacher_kv_neg, teacher_ca_neg, num_chunks_to_cache=6)
        drift_raw.cache_clean_video_prefix(x_hat_0, pos_emb, drift_kv, drift_ca, num_chunks_to_cache=6)

    # 3. 逐 chunk 调同一个 compute_piflow_chunk_loss（此时 drift_model=drift_raw, gamma=5.0！）
    for c in range(7):
        compute_piflow_chunk_loss(
            ..., chunk_idx=c, source_states=all_source_states[c],
            student_ca=None, drift_model=drift_raw, drift_kv=drift_kv, drift_ca=drift_ca,
            backward_scale=1.0 / 28, sync_on_last=(ga == 3 and c == 6),
        )

student_grad = torch.nn.utils.clip_grad_norm_(trainable_student_params, 1.0)
student_opt.step()
student_opt.zero_grad(set_to_none=True)   # 关键！立刻释放 5.7 GB 学生梯度，给 Phase B 腾显存！
```

此时回到 [`GuidedARTeacher.predict_guided_chunk`](../../ar_flowmap/guidance/guided_teacher.py#L143)（第 143-155 行），先前在 Stage 1 被跳过的**第 3 分支**终于激活了：
```python
if drift_model is not None and gamma != 1.0 and chunk_idx > 0:      # 严格只在非首块 c=1..6 开启！
    v_drift = drift_model.forward_chunk_readonly_kv(
        noisy_chunk=x_t_hat, sigma=sigma_t, prompt_embeds=pos_embeds,
        kv_cache=kv_cache_drift, crossattn_cache=ca_cache_drift, current_start_frame=c * 3,
    )
    v_star = v_star + (gamma - 1.0) * (v_pos.float() - v_drift.float())   # γ=5 -> +4*(v_pos - v_drift)
```
于是对所有非首块，引导目标速度完整变成论文 **Eq. (2)**：$v^\star = v_\phi + 4(v_\phi - v_\phi^-) + 4(v_\phi - v_\psi)$，把学生往“远离漂移”的方向推。

### Step 2.3：Phase B——立刻更新在线 Drift Model $n = 5$ 步
学生参数刚更新完，如果 $v_\psi$ 还停留在旧学生身上，下一轮给出的抗漂移方向就会滞后失准。所以严格按论文附录 C.4，紧接着进入 **Phase B**（[`stage2_piflow.py:446-496`](../../ar_flowmap/trainers/stage2_piflow.py#L446)），连续对 $v_\psi$ 做 **$n = 5$ 步更新**：

```python
for d_step in range(5):
    drift_opt.zero_grad(set_to_none=True)

    for ga in range(4):
        if d_step == 0:
            # 论文 Appendix C.4 规定：第 1 步直接复用刚才 Phase A 用过的那 4 条 rollout！
            x_hat_d, pos_emb_d = reused_rollouts[ga]
            x_hat_d = x_hat_d.to(device, dtype=torch.float32)
            pos_emb_d = pos_emb_d.to(device, dtype=torch.bfloat16)
        else:
            # 后 4 步：用刚刚更新完的 Student (no_grad) 在新 prompt 上现生成 4 条新 rollout！
            pos_emb_d = phase_b_embeds[(d_step - 1) * 4 + ga].to(device, dtype=torch.bfloat16)
            noise_d = torch.randn((1, 21, 16, 60, 104), device=device)
            raw_student.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_hat_d = raw_student.sample_video(
                    noise_d, pos_emb_d, student_kv, student_ca, num_steps=4, return_trajectory_states=False
                )

        # 用这条学生 rollout 训练 Drift Model v_psi
        compute_drift_model_loss(
            drift_model=drift_ddp, rollout_latents=x_hat_d, pos_embeds=pos_emb_d,
            drift_kv=drift_kv, drift_ca=drift_ca, shift=6.0,
            backward_scale=1.0 / 4, sync_on_last=(ga == 3),
        )

    torch.nn.utils.clip_grad_norm_(drift_ddp.parameters(), 1.0)
    drift_opt.step()
    drift_opt.zero_grad(set_to_none=True)              # 每步结束立刻清梯度
```

最后钻进 [`compute_drift_model_loss`](../../ar_flowmap/losses/piflow_loss.py#L179)（核心循环 [`piflow_loss.py:208-248`](../../ar_flowmap/losses/piflow_loss.py#L208)），看它如何给 $v_\psi$ 算流匹配损失：

```python
# 1. 先把学生 rollout 的前 6 个 chunk (chunks 0..5) 缓存进 drift_kv
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    drift_raw.cache_clean_video_prefix(x_hat, pos_embeds, drift_kv, drift_ca, num_chunks_to_cache=6)

# 2. 严格只遍历 c_idx = 1..6（跳过 chunk 0！因为首块没有历史漂移）
for c_idx in range(1, 7):
    x0_c = x_hat[:, c_idx*3 : (c_idx+1)*3]
    sig_c = warp_t(torch.empty((1,), device=device).uniform_(0.01, 0.99), shift=6.0)
    eps_c = torch.randn_like(x0_c)
    noisy_c  = (1.0 - sig_c.view(1,1,1,1,1)) * x0_c + sig_c.view(1,1,1,1,1) * eps_c
    target_c = eps_c - x0_c

    sync_ctx = nullcontext() if (not has_no_sync or (sync_on_last and c_idx == 6)) else drift_model.no_sync()
    with sync_ctx:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = drift_model(
                mode="chunk_readonly_kv", noisy_chunk=noisy_c, sigma=sig_c,
                prompt_embeds=pos_embeds, kv_cache=drift_kv,
                crossattn_cache=None,                  # 同样必须传 None，保证文本分支有梯度
                current_start_frame=c_idx * 3,
            )
        # 退出 autocast 后算流匹配 MSE，逐 chunk 反传
        c_loss = F.mse_loss(v_pred.float(), target_c.float())
        (c_loss * (backward_scale / 6.0)).backward()
```

**为什么这里不像 Stage 0 那样用 [`forward_teacher_forcing_packed`](../../ar_flowmap/models/causal_wan_hooks.py#L458)，而是改成了逐 chunk 只读 KV？**
我们最初确实用过 65K token 的 Packed-TF，但在 Stage 2 显存已经很紧时，`flex_attention` 建 `65536×65536` 掩码会瞬间申请 16 GB 直接 OOM；改成逐 chunk 只读 KV + 逐 chunk 反传后，激活峰值压到 ~3 GB，并且直接走 Hopper cuDNN FA3 反而更快。

Phase A + Phase B 交替循环 **64 轮**，最后落盘 [**`stage2_final.pt`**](../../outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt)，整个训练全部结束。

---

# 尾声：训练完怎么推理？（[`sample_piflow.py`](../../ar_flowmap/inference/sample_piflow.py) / [`sample_30s_deepforcing.py`](../../ar_flowmap/inference/sample_30s_deepforcing.py)）

推理阶段，**AR Teacher、Uncertainty Head、Drift Model 全部丢弃不用**（两种引导已经完全吸收进学生权重里了）。只需要在 [`sample_piflow.py`](../../ar_flowmap/inference/sample_piflow.py#L145) 中加载 [`stage2_final.pt`](../../outputs/p0_causal_forcing_piflow/stage2_sf_motion_aware_g5_n5/stage2_final.pt) 进 [`PiFlowStudent`](../../ar_flowmap/models/piflow_policy.py#L187)，调用我们在 Step 2.2 已经看过的 [`student.sample_video(noise, pos_emb, kv, ca, num_steps=4)`](../../ar_flowmap/models/piflow_policy.py#L333)：
- 每个 chunk 仅需 **4 次主干前向（无 CFG）**，每步用融合线性头从 `128 → 96 → 64 → 32 → 0` 确定性跳跃；
- 生成完 1 个 chunk 就写进 KV-Cache，继续生成下一个 chunk；
- 做 30 秒长视频时（[`ar_flowmap/inference/sample_30s_deepforcing.py`](../../ar_flowmap/inference/sample_30s_deepforcing.py)），只需通过 [`forward_deepforcing_chunk`](../../ar_flowmap/inference/sample_30s_deepforcing.py#L103) 把同样的 `backbone_state_dict` 和 [`DiscreteVelocityHead`](../../ar_flowmap/models/piflow_policy.py#L16) 挂到 [`third_party/DeepForcing`](../../third_party/DeepForcing/wan/modules/causal_model.py) 的 Deep Sink + Participative Compression 因果骨干上，即可连续自回归滚动 42 个 chunk（~31 秒）。
