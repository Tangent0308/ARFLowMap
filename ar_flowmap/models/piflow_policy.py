"""PDD-style K=128 Discrete-Velocity Policy for pi-Flow (Section 3, Appendix C.2 & C.5)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ar_flowmap.models.causal_wan_hooks import CausalWanFlowWrapper
from ar_flowmap.utils.sdpa_patch import make_shifted_grid


class DiscreteVelocityHead(nn.Module):
    """Expands Wan2.1's CausalHead linear projection by K=128 fixed noise-level intervals.

    Each interval j in [0, K-1] spans [tau_j, tau_{j+1}] on the shift=6 noise grid
    (0 = tau_0 < tau_1 < ... < tau_K = 1, where 0=clean, 1=noise).

    Supports:
      - Exact copy initialization from a pretrained CausalHead (so pi_theta(j) == v_phi at init)
      - Fused closed-form integration over any contiguous interval range [a, b) via a single
        merged linear projection W_{a:b} = sum_{j=a}^{b-1} (tau_{j+1} - tau_j) * W_j
      - Single-interval differentiable velocity prediction for Eq. (4) LSD loss
      - Zero-overhead inference via pre-merged linear projections per 4-NFE step
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        patch_size: Tuple[int, int, int],
        num_intervals: int = 128,
        shift: float = 6.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.patch_out_dim = math.prod(patch_size) * out_dim  # 1*2*2*16 = 64
        self.num_intervals = num_intervals
        self.shift = shift
        self.eps = eps

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / (dim ** 0.5))

        # Parameter tensors shaped [K, patch_out_dim, dim] and [K, patch_out_dim]
        self.weight = nn.Parameter(torch.zeros(num_intervals, self.patch_out_dim, dim))
        self.bias = nn.Parameter(torch.zeros(num_intervals, self.patch_out_dim))

        # Fixed shifted noise grid: taus[0]=0 (clean), taus[K]=1 (noise)
        taus = make_shifted_grid(num_intervals=num_intervals, shift=shift, dtype=torch.float32)
        self.register_buffer("taus", taus, persistent=True)
        self.register_buffer("dt", taus[1:] - taus[:-1], persistent=True)

    @classmethod
    def from_causal_head(
        cls,
        causal_head: nn.Module,
        num_intervals: int = 128,
        shift: float = 6.0,
    ) -> "DiscreteVelocityHead":
        """Copy-initialize all K=128 interval heads identically from pretrained CausalHead."""
        new_head = cls(
            dim=causal_head.dim,
            out_dim=causal_head.out_dim,
            patch_size=causal_head.patch_size,
            num_intervals=num_intervals,
            shift=shift,
            eps=causal_head.eps,
        )
        with torch.no_grad():
            new_head.modulation.copy_(causal_head.modulation)
            w = causal_head.head.weight.detach()  # [patch_out_dim, dim]
            b = causal_head.head.bias.detach()    # [patch_out_dim]
            new_head.weight.copy_(w.unsqueeze(0).expand(num_intervals, -1, -1))
            new_head.bias.copy_(b.unsqueeze(0).expand(num_intervals, -1))
        return new_head

    def _modulate(self, x_tok: torch.Tensor, e_head: torch.Tensor) -> torch.Tensor:
        """Apply Wan head LayerNorm + AdaLN modulation.

        Args:
            x_tok: [B, F * N_p, D]
            e_head: [B, F, 1, D]
        Returns:
            h_mod: [B, F * N_p, D]
        """
        b, f = e_head.shape[:2]
        frame_seqlen = x_tok.shape[1] // f
        e0, e1 = (self.modulation.unsqueeze(1) + e_head).chunk(2, dim=2)  # each [B, F, 1, D]
        x_norm = self.norm(x_tok).type_as(x_tok).unflatten(1, (f, frame_seqlen))
        h = x_norm * (1.0 + e1) + e0
        return h.flatten(1, 2)

    def _unpatchify(self, x_proj: torch.Tensor, grid_sizes: torch.Tensor) -> torch.Tensor:
        """Unpatchify [B, L, patch_out_dim] -> [B, F, C, H, W]."""
        b = x_proj.shape[0]
        f, hp, wp = grid_sizes[0].tolist()
        pt, ph, pw = self.patch_size
        c = self.out_dim
        u = x_proj.view(b, f, hp, wp, pt, ph, pw, c)
        u = u.permute(0, 1, 4, 7, 2, 5, 3, 6).contiguous()
        return u.view(b, f * pt, c, hp * ph, wp * pw)

    def predict_interval_velocity(
        self,
        x_tok: torch.Tensor,
        e_head: torch.Tensor,
        grid_sizes: torch.Tensor,
        interval_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable prediction of pi_theta(j | x_s, s, hist) for per-sample interval index j.

        Args:
            x_tok: [B, L, D]
            e_head: [B, F, 1, D]
            grid_sizes: [B, 3]
            interval_idx: Long tensor [B] with values in [0, K-1]
        Returns:
            v_pred: [B, F, C, H, W]
        """
        h_mod = self._modulate(x_tok, e_head)  # [B, L, D]
        w_sel = self.weight[interval_idx].to(dtype=h_mod.dtype)  # [B, patch_out_dim, D]
        b_sel = self.bias[interval_idx].to(dtype=h_mod.dtype)    # [B, patch_out_dim]
        proj = torch.bmm(h_mod, w_sel.transpose(1, 2)) + b_sel.unsqueeze(1)
        return self._unpatchify(proj, grid_sizes)

    def integrate_delta_x(
        self,
        x_tok: torch.Tensor,
        e_head: torch.Tensor,
        grid_sizes: torch.Tensor,
        start_idx: torch.Tensor,
        end_idx: torch.Tensor,
        end_fraction: float = 0.0,
    ) -> torch.Tensor:
        """Compute closed-form ODE displacement sum_{j=end_idx}^{start_idx-1} dt_j * pi_theta(j)
        plus optional partial interval `end_fraction * dt_{end_idx-1} * pi_theta(end_idx-1)` (for midpoint).

        Specifically, for source index `b = start_idx` and target interval `j = end_idx` (where 0 <= j < b <= K):
          - If end_fraction == 0.0: integrates from tau_b down to tau_{j+1} (sum over m in [j+1, b-1]).
            When j == b - 1, displacement is 0 (evaluating at tau_b).
          - If end_fraction == 0.5: integrates from tau_b down to midpoint (tau_j + tau_{j+1})/2
            (sum over m in [j+1, b-1] plus 0.5 * dt_j * pi_theta(j)).
          - If end_fraction == 1.0: integrates from tau_b down to tau_j (full sum over m in [j, b-1],
            used for jumping from tau_b -> tau_a during rollout / 4-NFE inference!).

        Args:
            start_idx: Long tensor [B] in [1, K] (noisier grid index b)
            end_idx: Long tensor [B] in [0, K-1] with end_idx < start_idx
            end_fraction: float in [0.0, 1.0] weighting interval `end_idx` itself
        Returns:
            delta_x: [B, F, C, H, W] in float32 (so x_target = x_source - delta_x)
        """
        h_mod = self._modulate(x_tok, e_head)  # [B, L, D]
        b = h_mod.shape[0]
        device = h_mod.device

        # Build per-sample interval weights alpha[n, m] in float32 for m in [0..K-1]
        k_arange = torch.arange(self.num_intervals, device=device).unsqueeze(0)  # [1, K]
        s_col = start_idx.to(device=device).unsqueeze(1)  # [B, 1]
        e_col = end_idx.to(device=device).unsqueeze(1)    # [B, 1]

        # Full intervals strictly above end_idx and below start_idx: (e_col < k < s_col)
        full_mask = ((k_arange > e_col) & (k_arange < s_col)).float()
        weights = full_mask * self.dt.to(device=device, dtype=torch.float32).unsqueeze(0)
        if end_fraction > 0.0:
            at_end = (k_arange == e_col).float()
            weights = weights + (end_fraction * at_end) * self.dt.to(device=device, dtype=torch.float32).unsqueeze(0)

        # Fuse weights into per-sample effective linear layer: W_eff [B, P, D], b_eff [B, P]
        # einsum over K=128 is tiny (~128 * 64 * 1536) and exact!
        w_f32 = self.weight.float()
        b_f32 = self.bias.float()
        w_eff = torch.einsum("bk,kpd->bpd", weights, w_f32).to(dtype=h_mod.dtype)
        b_eff = torch.einsum("bk,kp->bp", weights, b_f32).to(dtype=h_mod.dtype)

        proj = torch.bmm(h_mod, w_eff.transpose(1, 2)) + b_eff.unsqueeze(1)
        return self._unpatchify(proj, grid_sizes).float()


class PiFlowStudent(nn.Module):
    """Causal Wan2.1-1.3B student equipped with a K=128 DiscreteVelocityHead for pi-Flow."""

    def __init__(
        self,
        backbone_wrapper: CausalWanFlowWrapper,
        num_intervals: int = 128,
        shift: float = 6.0,
    ):
        super().__init__()
        self.backbone = backbone_wrapper
        # Replace CausalHead with DiscreteVelocityHead copy-initialized from CausalHead
        self.policy_head = DiscreteVelocityHead.from_causal_head(
            backbone_wrapper.model.head,
            num_intervals=num_intervals,
            shift=shift,
        )
        # Freeze unused legacy head so FSDP/Adam doesn't track dead parameters
        for p in self.backbone.model.head.parameters():
            p.requires_grad_(False)

    @property
    def taus(self) -> torch.Tensor:
        return self.policy_head.taus

    @property
    def num_intervals(self) -> int:
        return self.policy_head.num_intervals

    def forward_pre_head_chunk(
        self,
        noisy_chunk: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict]],
        current_start_frame: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run causal backbone up to pre-head features (x_tok, e_head, grid_sizes)."""
        return self.backbone.forward_chunk_readonly_kv(
            noisy_chunk=noisy_chunk,
            sigma=sigma,
            prompt_embeds=prompt_embeds,
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start_frame=current_start_frame,
            return_pre_head=True,
        )

    def forward(
        self,
        noisy_chunk: torch.Tensor,
        sigma: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict]],
        current_start_frame: int,
        interval_idx: Optional[torch.Tensor] = None,
        jump_range: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        """DDP-friendly forward: runs causal backbone and projects interval velocity or fused jump delta_x."""
        x_tok, e_head, grid_sizes = self.forward_pre_head_chunk(
            noisy_chunk=noisy_chunk,
            sigma=sigma,
            prompt_embeds=prompt_embeds,
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start_frame=current_start_frame,
        )
        if jump_range is not None:
            start_t, end_t = jump_range
            dx = self.policy_head.integrate_delta_x(
                x_tok, e_head, grid_sizes, start_idx=start_t, end_idx=end_t, end_fraction=1.0
            )
            return dx, x_tok, e_head, grid_sizes
        if interval_idx is not None:
            v_pred = self.policy_head.predict_interval_velocity(x_tok, e_head, grid_sizes, interval_idx)
            return v_pred, x_tok, e_head, grid_sizes
        return x_tok, e_head, grid_sizes

    @torch.no_grad()
    def sample_chunk(
        self,
        noise_chunk: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: Optional[List[Dict]],
        current_start_frame: int,
        num_steps: int = 4,
        return_trajectory_states: bool = False,
        num_source_states: int = 8,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[Tuple[int, torch.Tensor]]]:
        """Deterministic N-NFE rollout for one chunk [B, 3, 16, 60, 104].

        For num_steps=4 and K=128: jumps 128 -> 96 -> 64 -> 32 -> 0 (stride=32).
        If `return_trajectory_states=True` with `num_source_states=8`, also records the
        M=8 source states at grid indices {128, 112, 96, 80, 64, 48, 32, 16} by evaluating
        the exact closed-form sub-jumps inside each 4-NFE step (zero extra backbone NFEs!).
        """
        k_total = self.num_intervals
        assert k_total % num_steps == 0
        step_stride = k_total // num_steps
        sub_stride = k_total // num_source_states if return_trajectory_states else step_stride
        assert step_stride % sub_stride == 0

        b = noise_chunk.shape[0]
        device = noise_chunk.device
        x = noise_chunk.float()
        states: List[Tuple[int, torch.Tensor]] = []

        for s_idx in range(num_steps):
            grid_b = k_total - s_idx * step_stride
            grid_a = grid_b - step_stride
            sigma_b = self.taus[grid_b].to(device=device).expand(b)

            if return_trajectory_states:
                states.append((grid_b, x.clone()))

            x_tok, e_head, grid_sizes = self.forward_pre_head_chunk(
                noisy_chunk=x,
                sigma=sigma_b,
                prompt_embeds=prompt_embeds,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=current_start_frame,
            )

            # Record intermediate closed-form states inside [grid_a, grid_b) if M > num_steps
            if return_trajectory_states and sub_stride < step_stride:
                sub_b = grid_b - sub_stride
                while sub_b > grid_a:
                    start_t = torch.full((b,), grid_b, device=device, dtype=torch.long)
                    end_t = torch.full((b,), sub_b, device=device, dtype=torch.long)
                    # Integrate intervals [sub_b, grid_b - 1] -> end_fraction=1.0 at end_idx=sub_b
                    dx_sub = self.policy_head.integrate_delta_x(
                        x_tok, e_head, grid_sizes, start_idx=start_t, end_idx=end_t, end_fraction=1.0
                    )
                    states.append((sub_b, (x - dx_sub).clone()))
                    sub_b -= sub_stride

            # Full step jump: integrate intervals [grid_a, grid_b - 1]
            start_t = torch.full((b,), grid_b, device=device, dtype=torch.long)
            end_t = torch.full((b,), grid_a, device=device, dtype=torch.long)
            dx = self.policy_head.integrate_delta_x(
                x_tok, e_head, grid_sizes, start_idx=start_t, end_idx=end_t, end_fraction=1.0
            )
            x = x - dx

        if return_trajectory_states:
            return x, states
        return x

    @torch.no_grad()
    def sample_video(
        self,
        noise_video: torch.Tensor,
        prompt_embeds: torch.Tensor,
        kv_cache: List[Dict[str, torch.Tensor]],
        crossattn_cache: List[Dict],
        num_steps: int = 4,
        chunk_frames: int = 3,
        context_sigma: float = 0.0,
        return_trajectory_states: bool = False,
        num_source_states: int = 8,
    ):
        """Autoregressively generate a full 7-chunk video [B, 21, 16, 60, 104] in 4 NFE/chunk."""
        from ar_flowmap.models.causal_wan_hooks import reset_crossattn_cache, reset_kv_cache

        reset_kv_cache(kv_cache)
        reset_crossattn_cache(crossattn_cache)

        total_frames = noise_video.shape[1]
        assert total_frames % chunk_frames == 0
        num_chunks = total_frames // chunk_frames

        out_chunks: List[torch.Tensor] = []
        all_states: List[List[Tuple[int, torch.Tensor]]] = []

        for c in range(num_chunks):
            f0 = c * chunk_frames
            n_chunk = noise_video[:, f0 : f0 + chunk_frames]
            res = self.sample_chunk(
                noise_chunk=n_chunk,
                prompt_embeds=prompt_embeds,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=f0,
                num_steps=num_steps,
                return_trajectory_states=return_trajectory_states,
                num_source_states=num_source_states,
            )
            if return_trajectory_states:
                x0_chunk, traj = res
                all_states.append(traj)
            else:
                x0_chunk = res
            out_chunks.append(x0_chunk)

            # Cache clean generated chunk into KV cache for subsequent chunks
            if c < num_chunks - 1:
                self.backbone.cache_clean_chunk(
                    clean_chunk=x0_chunk,
                    prompt_embeds=prompt_embeds,
                    kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start_frame=f0,
                    context_sigma=context_sigma,
                )

        video_latent = torch.cat(out_chunks, dim=1)
        if return_trajectory_states:
            return video_latent, all_states
        return video_latent
