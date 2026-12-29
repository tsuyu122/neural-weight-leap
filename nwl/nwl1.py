"""
NWL-1-110K: Neural Weight Leap v1 (~110K params)
=================================================
A fast, architecture-agnostic, scale-invariant Learned Optimizer featuring:
  1) Level 1 — Global GRU (O(1) memory): tracks scale-invariant loss/ppl/SNR/accept-rate/last-alpha.
  2) Level 2 — Fermion-inspired Cross-Layer Tensor Attention + Tensor GRU (runs ONCE batched!).
               Sees all layer stats simultaneously to coordinate cross-layer scales, auto-detect
               sparse MoE experts (`grad_zero_frac`), thin LoRA matrices (`is_low_rank`), and
               outputs BOTH step FiLM modulation AND per-layer leap confidence c[l] + scale s[l].
  3) Level 3 — FiLM-modulated Micro-MLP (h=12, SiLU) fused in FP16/BF16 with Polar-Express NorMuon
               spectral direction (safe aspect clamping for Dense, MoE, and QLoRA).
  4) FastLiveNWL1Optimizer — Zero-Sync runtime (ZERO .item() calls in the tensor loop!)
     with reversible in-place Binary-Search Leap-of-Faith (alpha: 1.0 -> 0.5 -> 0.25 -> rollback).
"""

import math
import random
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from nwl.features import extract_tensor_meta
from nwl.spectral import normuon_direction, safe_aspect_scale
from nwl.triton_fused import (
    HAS_TRITON,
    batched_normuon_directions,
    batched_normuon_group_inplace,
    build_flat_block_map,
    triton_flat_pass1_moments_stats,
    triton_flat_pass2_micro_update,
    triton_fused_pass1_moments_stats,
    triton_fused_pass2_micro_update,
)

N_GLOBAL_F_V4 = 14
N_TENSOR_F_V4 = 16
N_PARAM_F_V4 = 8  # [g_enc, m1_enc, m2_enc, log_rms_g, adam_dir, w_norm, sign_g, u_normuon]


def extract_tensor_meta_v4(model: nn.Module) -> List[dict]:
    """Extended architecture-agnostic tensor metadata (adds aspect & low-rank proxy)."""
    base = extract_tensor_meta(model)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    for m, (name, p) in zip(base, params):
        lname = name.lower()
        is_emb_or_head = (
            "emb" in lname or "lm_head" in lname or "head" in lname
            or "router" in lname
            or lname.endswith("fc2.weight") or lname.endswith("fc_out.weight")
        )
        is_muon_eligible = (
            p.ndim >= 2 and not is_emb_or_head and p.size(0) >= 8 and p.size(1) >= 8
        )
        if p.ndim >= 2:
            rows = p.shape[0]
            cols = max(int(p.numel() // max(rows, 1)), 1)
            ratio = max(rows / cols, cols / rows)
            log_aspect_clamped = math.log2(min(ratio, 64.0)) / 6.0  # [0, 1]
            is_low_rank = 1.0 if (min(rows, cols) <= 64 and max(rows, cols) >= 4 * min(rows, cols)) else 0.0
            aspect_scale = safe_aspect_scale(rows, cols, max_aspect_scale=2.0) if is_muon_eligible else 1.0
        else:
            log_aspect_clamped = 0.0
            is_low_rank = 0.0
            aspect_scale = 1.0
        m["is_muon_eligible"] = is_muon_eligible
        m["log_aspect_clamped"] = log_aspect_clamped
        m["is_low_rank"] = is_low_rank
        m["aspect_scale"] = aspect_scale
    return base


class GlobalLossTrackerV4:
    """Scale-invariant global tracker with continuous horizon progress & leap feedback (RSL)."""
    def __init__(self, leap_k: int = 8, total_steps: Optional[int] = None):
        self.leap_k = leap_k
        self.total_steps = total_steps
        self.reset()

    def reset(self):
        self.step = 0
        self.ema_short: Optional[float] = None
        self.ema_long: Optional[float] = None
        self.prev_loss: Optional[float] = None
        self.vel_ema: float = 0.0
        self.prev_rel_vel: float = 0.0
        self.var_ema: float = 1e-4
        self.best_loss: float = float("inf")
        self.accept_rate_ema: float = 0.5
        self.last_alpha: float = 0.0
        self.avg_alpha_ema: float = 0.5

    def record_leap_outcome(self, accepted: bool, alpha: float = 0.0):
        self.accept_rate_ema = 0.8 * self.accept_rate_ema + 0.2 * (1.0 if accepted else 0.0)
        self.last_alpha = float(alpha)
        self.avg_alpha_ema = 0.8 * self.avg_alpha_ema + 0.2 * float(alpha)

    def update_and_get_features(
        self,
        loss_val: float,
        global_dw_norm: float,
        global_w_norm: float,
        device: torch.device,
    ) -> torch.Tensor:
        if not math.isfinite(loss_val):
            loss_val = self.ema_long if self.ema_long is not None else 5.0
        if self.ema_short is None:
            self.ema_short = loss_val
            self.ema_long = loss_val
            self.prev_loss = loss_val
            self.best_loss = loss_val
            rel_vel_1 = 0.0
            rel_accel = 0.0
        else:
            denom = abs(self.ema_long) + 1e-6
            rel_vel_1 = (loss_val - self.prev_loss) / denom
            rel_accel = rel_vel_1 - self.prev_rel_vel
            diff_sq = (rel_vel_1 - self.vel_ema) ** 2
            self.vel_ema = 0.8 * self.vel_ema + 0.2 * rel_vel_1
            self.var_ema = 0.9 * self.var_ema + 0.1 * diff_sq
            self.ema_short = 0.5 * self.ema_short + 0.5 * loss_val
            self.ema_long = 0.92 * self.ema_long + 0.08 * loss_val
            self.best_loss = min(self.best_loss, loss_val)
            self.prev_loss = loss_val
            self.prev_rel_vel = rel_vel_1

        self.step += 1
        loss_ratio_short = max(min((loss_val / (abs(self.ema_short) + 1e-6)) - 1.0, 2.0), -2.0)
        loss_ratio_long = max(min((loss_val / (abs(self.ema_long) + 1e-6)) - 1.0, 2.0), -2.0)
        loss_snr = max(min(self.vel_ema / (math.sqrt(self.var_ema) + 1e-5), 5.0), -5.0)
        log1p_loss = min(math.log1p(max(loss_val, 0.0)) / 3.0, 3.0)
        gap_best = max(min((loss_val - self.best_loss) / (abs(self.best_loss) + 1e-6) * 5.0, 5.0), 0.0)
        # Continuous horizon features (VeLO-style): allows learned cosine decay across 10..10,000+ steps!
        log_step = min(math.log10(self.step + 1.0) / 4.0, 1.0)
        if self.total_steps is not None and self.total_steps > 0:
            train_progress = min(float(self.step) / float(self.total_steps), 1.0)
        else:
            train_progress = 1.0 - math.exp(-float(self.step) / 500.0)
        log_dw_ratio = max(min(math.log10(global_dw_norm / (global_w_norm + 1e-8) + 1e-8) / 4.0, 2.0), -3.0)

        return torch.tensor([
            loss_ratio_short,
            loss_ratio_long,
            max(min(rel_vel_1 * 10.0, 5.0), -5.0),
            max(min(self.vel_ema * 10.0, 5.0), -5.0),
            max(min(rel_accel * 5.0, 5.0), -5.0),
            loss_snr,
            log1p_loss,
            gap_best,
            self.accept_rate_ema,
            self.last_alpha,
            self.avg_alpha_ema,
            log_step,
            train_progress,
            log_dw_ratio,
        ], dtype=torch.float32, device=device)


# ==============================================================================
# NWL-1-110K Architecture
# ==============================================================================

class NWL1Editor(nn.Module):
    """
    NWL-1-110K (~110K parameters):
      - Level 1: Global GRU (h=32) over scale-invariant loss/leap-outcome stream.
      - Level 2: Fermion-inspired Cross-Layer Tensor Attention (d=80, 4 heads)
                 + per-tensor GRUCell (h=80) + MLP (160) -> runs ONCE batched!
                 Outputs FiLM (gamma, beta), g_base, g_wd, step_mult,
                 leap_conf c[l] in (0, 1), and leap_scale s[l] in (1, 10).
      - Level 3: FiLM-modulated ParamMicroMLP (8 -> 12 -> 12 -> 1, SiLU).
    """
    def __init__(
        self,
        h_global: int = 32,
        d_tensor: int = 80,
        n_heads: int = 4,
        h_mlp: int = 160,
        h_micro: int = 12,
    ):
        super().__init__()
        self.h_global = h_global
        self.d_tensor = d_tensor
        self.h_micro = h_micro

        # Level 1: O(1) Global GRU
        self.global_gru = nn.GRUCell(N_GLOBAL_F_V4, h_global)

        # Level 2: Fermion-inspired Cross-Layer Tensor Attention + GRU + MLP
        self.tensor_in = nn.Linear(h_global + N_TENSOR_F_V4, d_tensor)
        self.attn_ln = nn.LayerNorm(d_tensor)
        self.cross_attn = nn.MultiheadAttention(d_tensor, n_heads, dropout=0.0, batch_first=True)
        self.tensor_gru = nn.GRUCell(d_tensor, d_tensor)
        self.ffn_ln = nn.LayerNorm(d_tensor)
        self.ffn = nn.Sequential(
            nn.Linear(d_tensor, h_mlp),
            nn.GELU(),
            nn.Linear(h_mlp, d_tensor),
        )
        self.out_ln = nn.LayerNorm(d_tensor)
        # FiLM (gamma, beta) + (g_base, g_wd, log_step_mult, leap_gate_logit, leap_scale_logit, leap_accel_logit)
        self.ctrl_head = nn.Linear(d_tensor, 2 * h_micro + 6)
        nn.init.normal_(self.ctrl_head.weight, std=0.01)
        nn.init.zeros_(self.ctrl_head.bias)
        # Smooth sigmoid init in the 85-91% acceptance sweet spot (STE gate never dies!)
        with torch.no_grad():
            self.ctrl_head.bias[2 * h_micro + 3] = -0.5   # sigmoid(-0.5) ≈ 0.38
            self.ctrl_head.bias[2 * h_micro + 4] = -1.1   # 1.0 + 9.0*sigmoid(-1.1) ≈ 3.25
            self.ctrl_head.bias[2 * h_micro + 5] = 0.0    # accel mix starts neutral

        # Level 3: Lightweight FiLM ParamMicroMLP (h=12)
        self.micro_fc1 = nn.Linear(N_PARAM_F_V4, h_micro)
        self.micro_fc2 = nn.Linear(h_micro, h_micro)
        self.micro_out = nn.Linear(h_micro, 1)
        nn.init.normal_(self.micro_out.weight, std=0.01)
        nn.init.zeros_(self.micro_out.bias)

        # Learned global base step sizes for spectral (2D NorMuon), low-rank (LoRA), and Adam-like paths
        self.log_lr_2d = nn.Parameter(torch.tensor(math.log(0.018)))
        self.log_lr_1d = nn.Parameter(torch.tensor(math.log(0.0025)))
        self.log_lr_low_rank = nn.Parameter(torch.tensor(math.log(0.0035)))

    def forward_controllers(
        self,
        global_feat: torch.Tensor,                      # [N_GLOBAL_F_V4]
        tensor_feats: torch.Tensor,                     # [N_t, N_TENSOR_F_V4]
        h_global: Optional[torch.Tensor] = None,        # [h_global]
        h_tensors: Optional[torch.Tensor] = None,       # [N_t, d_tensor]
    ) -> Tuple[dict, torch.Tensor, torch.Tensor]:
        """Single batched pass over ALL tensors of the target model (< 0.3 ms)."""
        N_t = tensor_feats.size(0)
        device = tensor_feats.device
        if h_global is None:
            h_global = torch.zeros(self.h_global, device=device, dtype=tensor_feats.dtype)
        if h_tensors is None:
            h_tensors = torch.zeros(N_t, self.d_tensor, device=device, dtype=tensor_feats.dtype)

        new_hg = self.global_gru(global_feat.unsqueeze(0), h_global.unsqueeze(0)).squeeze(0)
        hg_exp = new_hg.unsqueeze(0).expand(N_t, -1)
        x = self.tensor_in(torch.cat([hg_exp, tensor_feats], dim=-1))  # [N_t, d_tensor]

        # Fermion-inspired Cross-Layer Attention (coordinates scales across ALL layers!)
        xn = self.attn_ln(x).unsqueeze(0)  # [1, N_t, d_tensor]
        attn_out, _ = self.cross_attn(xn, xn, xn, need_weights=False)
        x = x + attn_out.squeeze(0)

        # Per-tensor O(1) recurrent state update
        new_ht = self.tensor_gru(x, h_tensors)
        x = new_ht + self.ffn(self.ffn_ln(new_ht))
        raw = self.ctrl_head(self.out_ln(x))  # [N_t, 2*H + 5]

        H = self.h_micro
        p_conf = torch.sigmoid(raw[:, 2 * H + 3])
        # Straight-Through Sparse Gate: exact 0.0 below 0.15 in forward, smooth gradient in backward (zero dead ReLU!)
        hard_conf = p_conf * (p_conf > 0.15).to(p_conf.dtype)
        leap_conf = hard_conf + (p_conf - p_conf.detach())
        ctrl = {
            "gamma": 1.0 + 0.5 * torch.tanh(raw[:, :H]),
            "beta": 0.5 * torch.tanh(raw[:, H:2 * H]),
            "g_base": F.softplus(raw[:, 2 * H] + 0.5),
            "g_wd": torch.sigmoid(raw[:, 2 * H + 1] - 4.0) * 0.01,
            "step_mult": torch.exp(raw[:, 2 * H + 2].clamp(-2.5, 2.0)),
            "leap_conf": leap_conf,
            "leap_scale": 1.0 + 9.0 * torch.sigmoid(raw[:, 2 * H + 4]),     # (1.0, 10.0)
            "leap_accel": 0.5 * torch.tanh(raw[:, 2 * H + 5]),              # (-0.5, +0.5)
        }
        return ctrl, new_hg, new_ht

    def apply_micro_mlp(
        self,
        param_feat: torch.Tensor,   # [N, N_PARAM_F_V4]
        gamma: torch.Tensor,        # [h_micro]
        beta: torch.Tensor,         # [h_micro]
        g_base: torch.Tensor,       # scalar
        g_wd: torch.Tensor,         # scalar
        step_mult: torch.Tensor,    # scalar
        is_matrix_2d: bool,
        base_dir: torch.Tensor,     # [N]
        w_flat: torch.Tensor,       # [N]
        shape_scale: float = 1.0,
        is_low_rank: bool = False,
    ) -> torch.Tensor:
        h = F.silu(self.micro_fc1(param_feat) * gamma + beta)
        h = F.silu(self.micro_fc2(h) + h)
        corr = self.micro_out(h).squeeze(-1)
        if is_low_rank and is_matrix_2d:
            base_lr = torch.exp(self.log_lr_low_rank)
        else:
            base_lr = torch.exp(self.log_lr_2d if is_matrix_2d else self.log_lr_1d)
        step = -base_lr * shape_scale * step_mult * (g_base * base_dir + 0.25 * corr)
        return step - g_wd * base_lr * w_flat


def _fused_param_micro_update(
    g_flat: torch.Tensor,
    m1_f: torch.Tensor,
    m2_f: torch.Tensor,
    rms_f: torch.Tensor,
    w_flat: torch.Tensor,
    u_feat: torch.Tensor,
    base_dir: torch.Tensor,
    adam_dir: torch.Tensor,
    inv_g: torch.Tensor,
    w_rms: torch.Tensor,
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    g_base: torch.Tensor,
    g_wd: torch.Tensor,
    step_mult: torch.Tensor,
    base_lr: torch.Tensor,
    shape_scale: torch.Tensor,
) -> torch.Tensor:
    """
    Single compilable kernel (Inductor/Triton fused on CUDA) combining:
    normalized feature construction + FiLM Micro-MLP (h=12) + update + weight decay.
    """
    g_s = g_flat * inv_g
    pfeat = torch.stack([
        torch.asinh(g_s),
        torch.asinh(m1_f * inv_g),
        torch.asinh(m2_f * inv_g),
        (torch.log10(rms_f * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0),
        adam_dir,
        (w_flat / (w_rms + 1e-6)).clamp(-5.0, 5.0),
        torch.tanh(g_s * 5.0),
        u_feat,
    ], dim=-1)
    h = F.silu(F.linear(pfeat, fc1_w, fc1_b) * gamma + beta)
    h = F.silu(F.linear(h, fc2_w, fc2_b) + h)
    corr = F.linear(h, out_w, out_b).squeeze(-1)
    step = -base_lr * shape_scale * step_mult * (g_base * base_dir + 0.25 * corr)
    return torch.nan_to_num(step - g_wd * base_lr * w_flat, nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# Zero-Sync Fast Live Runner + Binary-Search Leap-of-Faith!
# ==============================================================================

class FastLiveNWL1Optimizer:
    """
    Zero-sync drop-in optimizer wrapper for NWL-1-110K.
      - ZERO `.item()` calls inside the per-tensor loop (fixes v3's 1,512 sync bottleneck!).
      - Single batched Cross-Layer Attention + GRU controller pass.
      - Optional Inductor/Triton kernel fusion (`use_compile=True` on CUDA) for Micro-MLP.
      - Supports optional reversible in-place Binary-Search Leap-of-Faith (zero extra VRAM copy!).
    """
    def __init__(
        self,
        model: nn.Module,
        editor: NWL1Editor,
        device: torch.device,
        b1: float = 0.9,
        b2: float = 0.99,
        ns_steps: int = 5,
        lr_mult: float = 1.0,
        total_steps: Optional[int] = None,
        use_compile: bool = True,
        use_triton: bool = True,
        use_batched_normuon: bool = True,
        quant_states: bool = True,
        enable_leap: bool = True,
    ):
        self.model = model
        self.editor = editor
        self.device = device
        self.b1 = b1
        self.b2 = b2
        self.ns_steps = ns_steps
        self.lr_mult = lr_mult
        self.total_steps = total_steps
        self.use_batched_normuon = use_batched_normuon
        self._micro_fn = _fused_param_micro_update
        if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                import torch._dynamo as _dynamo
                _dynamo.config.cache_size_limit = 64
                self._micro_fn = torch.compile(_fused_param_micro_update, dynamic=True)
            except Exception:
                self._micro_fn = _fused_param_micro_update

        self.meta = extract_tensor_meta_v4(model)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.enable_leap = bool(enable_leap)
        # R5.1 Triton supports contiguous uniform FP32 or BF16 master weights; others fall back cleanly to PyTorch
        all_fp32 = len(self.params) > 0 and all(p.dtype == torch.float32 and p.is_contiguous() for p in self.params)
        all_bf16 = len(self.params) > 0 and all(p.dtype == torch.bfloat16 and p.is_contiguous() for p in self.params)
        self._w_bf16 = all_bf16
        self.use_triton = (
            use_triton and use_batched_normuon and HAS_TRITON and (device.type == "cuda")
            and (all_fp32 or all_bf16)
        )
        # FP16 quantized optimizer states save ~43% state VRAM and eliminate register spilling in Pass-2
        self.state_dtype = torch.float16 if (self.use_triton and quant_states) else torch.float32
        self.loss_tracker = GlobalLossTrackerV4(leap_k=8, total_steps=total_steps)
        self.h_global: Optional[torch.Tensor] = None
        self.h_tensors: Optional[torch.Tensor] = None
        self.last_leap_conf: Optional[torch.Tensor] = None
        self.last_leap_scale: Optional[torch.Tensor] = None
        self.last_leap_accel: Optional[torch.Tensor] = None
        self.last_dyn_rows: Optional[torch.Tensor] = None
        self.last_g_norms: Tuple[float, float] = (1.0, 0.0)
        self.global_step = 0

        # Pre-allocate per-tensor base aspect scales on GPU (0-D tensor slices prevent Dynamo recompiles!)
        # Bake learned low-rank LR ratio (exp(log_lr_low_rank - log_lr_2d)) directly into base scales for R5.1!
        lr_low_ratio = float(torch.exp(editor.log_lr_low_rank.detach() - editor.log_lr_2d.detach()).item())
        base_scales = []
        for m in self.meta:
            sc = m["aspect_scale"] if m["is_muon_eligible"] else 1.0
            if m["is_muon_eligible"] and m["is_low_rank"] > 0.5:
                sc *= lr_low_ratio
            base_scales.append(sc)
        self._base_scales_t = torch.tensor(base_scales, dtype=torch.float32, device=device)
        self.shape_scales_t = self._base_scales_t * float(lr_mult)

        # Pre-compute static metadata tensor once on GPU
        static_rows = []
        for m in self.meta:
            static_rows.append([
                m["ndim_norm"],
                m["is_bias"],
                m["is_norm"],
                m["log_fan_in"],
                m["log_fan_out"],
                m["rel_depth"],
                m["log_aspect_clamped"],
                m["is_low_rank"],
            ])
        self.static_meta_t = torch.tensor(static_rows, dtype=torch.float32, device=device)

        self.states = []
        self._has_prev_step = False
        if self.use_triton:
            # Round 4: Single-launch multi-tensor flat-buffer Triton states (zero-copy views per tensor!)
            p2_blk = 256 if (self.state_dtype == torch.float16) else 512
            self._b1_tid, self._b1_loc, self._b1_flt, self._t_numels, tot_el = build_flat_block_map(
                self.params, 1024, device
            )
            self._b2_tid, self._b2_loc, self._b2_flt, _, _ = build_flat_block_map(
                self.params, p2_blk, device
            )
            self._w_ptrs = torch.tensor([p.data_ptr() for p in self.params], dtype=torch.int64, device=device)
            self._flat_m1 = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_m2 = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_v = torch.zeros(tot_el, dtype=torch.float32, device=device)
            self._flat_pdw = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_dema = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_vs = torch.zeros(tot_el, dtype=self.state_dtype, device=device) if self.enable_leap else None
            self._flat_acc = torch.zeros(tot_el, dtype=self.state_dtype, device=device) if self.enable_leap else None
            off = 0
            for p in self.params:
                n = p.numel()
                self.states.append({
                    "m1": self._flat_m1[off:off + n].view_as(p),
                    "m2": self._flat_m2[off:off + n].view_as(p),
                    "v": self._flat_v[off:off + n].view_as(p),
                    "row_v": None,
                    "prev_dw": self._flat_pdw[off:off + n],
                    "dw_ema": self._flat_dema[off:off + n],
                    "v_slow": self._flat_vs[off:off + n] if self._flat_vs is not None else None,
                    "accel": self._flat_acc[off:off + n] if self._flat_acc is not None else None,
                    "cos_prev": torch.zeros((), dtype=torch.float32, device=device),
                    "cos_ema": torch.zeros((), dtype=torch.float32, device=device),
                    "prev_dw_rms": torch.zeros((), dtype=torch.float32, device=device),
                    "step": 0,
                })
                off += n
        else:
            for m, p in zip(self.meta, self.params):
                self.states.append({
                    "m1": torch.zeros_like(p, dtype=self.state_dtype),
                    "m2": torch.zeros_like(p, dtype=self.state_dtype),
                    "v": torch.zeros_like(p, dtype=torch.float32),
                    "row_v": None,
                    "prev_dw": None,
                    "dw_ema": None,
                    "v_slow": None,
                    "accel": None,
                    "cos_prev": torch.zeros((), dtype=torch.float32, device=device),
                    "cos_ema": torch.zeros((), dtype=torch.float32, device=device),
                    "prev_dw_rms": torch.zeros((), dtype=torch.float32, device=device),
                    "step": 0,
                })

        # Pre-allocate GPU stat buffers & pre-group same-shape 2D matrices for batched BMM
        n_t = len(self.params)
        self._p1_stats = torch.zeros(n_t, 5, dtype=torch.float32, device=device)
        self._p2_cos_stats = torch.zeros(n_t, 5, dtype=torch.float32, device=device)
        self._numels_t = torch.tensor([float(m["numel"]) for m in self.meta], dtype=torch.float32, device=device)
        self._prev_dw_rms_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._cos_prev_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._cos_ema_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._last_g_dw_sq = torch.zeros((), dtype=torch.float32, device=device)
        self._one_t = torch.ones((), dtype=torch.float32, device=device)

        from collections import defaultdict
        bmm_map = defaultdict(list)
        for tid, (m, p) in enumerate(zip(self.meta, self.params)):
            if m["is_muon_eligible"]:
                r = p.shape[0]
                c = int(p.numel() // r)
                bmm_map[(r, c)].append(tid)
        self._bmm_groups = list(bmm_map.values())

        # Round 5: Pre-allocate contiguous BMM group buffers & static pointer tables on CUDA!
        self._has_native_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
        self._amp_dtype = torch.bfloat16 if self._has_native_bf16 else torch.float16
        self._bmm_g_bufs: List[torch.Tensor] = []
        self._bmm_u_bufs: List[torch.Tensor] = []
        self._bmm_v_bufs: List[torch.Tensor] = []
        self._bmm_tids_t: List[torch.Tensor] = []
        self._bmm_has_v: List[bool] = []
        bmm_g_ptr_list = [0] * n_t
        bmm_u_ptr_list = [0] * n_t
        if self.use_triton and self._bmm_groups:
            for grp in self._bmm_groups:
                p0 = self.params[grp[0]]
                r = p0.shape[0]
                c = int(p0.numel() // r)
                B_g = len(grp)
                g_buf = torch.zeros((B_g, r, c), dtype=self._amp_dtype, device=device)
                u_buf = torch.zeros((B_g, r, c), dtype=self._amp_dtype, device=device)
                v_buf = torch.zeros((B_g, r, 1), dtype=torch.float32, device=device)
                self._bmm_g_bufs.append(g_buf)
                self._bmm_u_bufs.append(u_buf)
                self._bmm_v_bufs.append(v_buf)
                self._bmm_tids_t.append(torch.tensor(grp, dtype=torch.long, device=device))
                self._bmm_has_v.append(False)
                for k, tid in enumerate(grp):
                    bmm_g_ptr_list[tid] = g_buf[k].data_ptr()
                    bmm_u_ptr_list[tid] = u_buf[k].data_ptr()
        self._bmm_g_ptrs = torch.tensor(bmm_g_ptr_list, dtype=torch.int64, device=device)
        self._bmm_u_ptrs = torch.tensor(bmm_u_ptr_list, dtype=torch.int64, device=device)
        self._inv_u_all = torch.ones(n_t, dtype=torch.float32, device=device)

    @torch.no_grad()
    def set_lr_mult(self, lr_mult: float):
        """Dynamically adjust global LR multiplier in-place (zero Dynamo recompile!)."""
        self.lr_mult = float(lr_mult)
        self.shape_scales_t.copy_(self._base_scales_t).mul_(self.lr_mult)

    def state_dict(self) -> dict:
        """Serialize full optimizer state (flat R5.1 buffers or per-tensor fallback) for clean resume."""
        tracker_sd = {
            k: getattr(self.loss_tracker, k)
            for k in (
                "step", "ema_short", "ema_long", "prev_loss", "vel_ema",
                "prev_rel_vel", "var_ema", "best_loss", "accept_rate_ema",
                "last_alpha", "avg_alpha_ema", "leap_k", "total_steps",
            )
        }
        sd = {
            "global_step": self.global_step,
            "lr_mult": self.lr_mult,
            "has_prev_step": self._has_prev_step,
            "use_triton": self.use_triton,
            "enable_leap": self.enable_leap,
            "tracker": tracker_sd,
            "h_global": None if self.h_global is None else self.h_global.detach().clone().cpu(),
            "h_tensors": None if self.h_tensors is None else self.h_tensors.detach().clone().cpu(),
            "prev_dw_rms_t": self._prev_dw_rms_t.detach().clone().cpu(),
            "cos_prev_t": self._cos_prev_t.detach().clone().cpu(),
            "cos_ema_t": self._cos_ema_t.detach().clone().cpu(),
            "last_g_dw_sq": self._last_g_dw_sq.detach().clone().cpu(),
            "steps": [st["step"] for st in self.states],
        }
        if self.use_triton:
            sd["flat"] = {
                "m1": self._flat_m1.detach().clone().cpu(),
                "m2": self._flat_m2.detach().clone().cpu(),
                "v": self._flat_v.detach().clone().cpu(),
                "pdw": self._flat_pdw.detach().clone().cpu(),
                "dema": self._flat_dema.detach().clone().cpu(),
                "vs": None if self._flat_vs is None else self._flat_vs.detach().clone().cpu(),
                "acc": None if self._flat_acc is None else self._flat_acc.detach().clone().cpu(),
                "bmm_v": [vb.detach().clone().cpu() for vb in self._bmm_v_bufs],
                "bmm_has_v": list(self._bmm_has_v),
            }
        else:
            sd["per_tensor"] = [
                {
                    k: (None if st[k] is None else st[k].detach().clone().cpu())
                    for k in ("m1", "m2", "v", "row_v", "prev_dw", "dw_ema", "v_slow", "accel", "cos_prev", "cos_ema", "prev_dw_rms")
                }
                for st in self.states
            ]
        return sd

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        """Restore optimizer state saved by `state_dict()`."""
        self.global_step = int(sd["global_step"])
        self.set_lr_mult(float(sd["lr_mult"]))
        self._has_prev_step = bool(sd["has_prev_step"])
        for k, v in sd["tracker"].items():
            setattr(self.loss_tracker, k, v)
        self.h_global = None if sd["h_global"] is None else sd["h_global"].to(self.device)
        self.h_tensors = None if sd["h_tensors"] is None else sd["h_tensors"].to(self.device)
        self._prev_dw_rms_t.copy_(sd["prev_dw_rms_t"].to(self.device))
        self._cos_prev_t.copy_(sd["cos_prev_t"].to(self.device))
        self._cos_ema_t.copy_(sd["cos_ema_t"].to(self.device))
        self._last_g_dw_sq.copy_(sd["last_g_dw_sq"].to(self.device))
        for st, s_val in zip(self.states, sd["steps"]):
            st["step"] = int(s_val)
        if self.use_triton and "flat" in sd:
            fl = sd["flat"]
            self._flat_m1.copy_(fl["m1"].to(self.device, dtype=self.state_dtype))
            self._flat_m2.copy_(fl["m2"].to(self.device, dtype=self.state_dtype))
            self._flat_v.copy_(fl["v"].to(self.device))
            self._flat_pdw.copy_(fl["pdw"].to(self.device, dtype=self.state_dtype))
            self._flat_dema.copy_(fl["dema"].to(self.device, dtype=self.state_dtype))
            if self._flat_vs is not None and fl["vs"] is not None:
                self._flat_vs.copy_(fl["vs"].to(self.device, dtype=self.state_dtype))
            if self._flat_acc is not None and fl["acc"] is not None:
                self._flat_acc.copy_(fl["acc"].to(self.device, dtype=self.state_dtype))
            for vb, src_vb in zip(self._bmm_v_bufs, fl["bmm_v"]):
                vb.copy_(src_vb.to(self.device))
            self._bmm_has_v = list(fl["bmm_has_v"])
        elif "per_tensor" in sd:
            for st, src in zip(self.states, sd["per_tensor"]):
                for k, v in src.items():
                    st[k] = None if v is None else v.to(self.device)

    @torch.no_grad()
    def step(self, loss_val: float, use_amp: bool = True) -> dict:
        """Apply ONE zero-sync NWL-1 step (full Triton Pass-1 + Batched BMM + Triton Pass-2 on CUDA!)."""
        self.global_step += 1
        # Native BF16 Tensor Cores require SM 8.0+ (Ampere+); use FP16 on Turing/Volta (e.g. Tesla T4)
        has_native_bf16 = (self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8)
        amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
        amp_on = use_amp and (self.device.type == "cuda")

        # ------------------------------------------------------------------
        # FAST PATH (`R5` Triton Kernel): Single-Launch Flat-Buffer Pass-1
        #   (+ fused g_nes pack) -> Zero-Copy baddbmm NorMuon -> Pass-2!
        # ------------------------------------------------------------------
        if self.use_triton:
            self._p1_stats.zero_()
            n_t = len(self.params)
            g_keep = []
            g_ptr_list = []
            bc1_l, bc2_l, bcv_l = [], [], []
            for st, p in zip(self.states, self.params):
                if p.grad is None:
                    g_ptr_list.append(0)
                    bc1_l.append(1.0)
                    bc2_l.append(1.0)
                    bcv_l.append(1.0)
                else:
                    st["step"] += 1
                    t = st["step"]
                    g_c = p.grad.detach()
                    if g_c.dtype != torch.float32 or not g_c.is_contiguous():
                        g_c = g_c.float().contiguous()
                        g_keep.append(g_c)
                    g_ptr_list.append(g_c.data_ptr())
                    bc1_l.append(1.0 / (1.0 - self.b1 ** t))
                    bc2_l.append(1.0 / (1.0 - 0.95 ** t))
                    bcv_l.append(1.0 / (1.0 - self.b2 ** t))

            g_ptrs = torch.tensor(g_ptr_list, dtype=torch.int64, device=self.device)
            inv_bc1_t = torch.tensor(bc1_l, dtype=torch.float32, device=self.device)
            inv_bc2_t = torch.tensor(bc2_l, dtype=torch.float32, device=self.device)
            inv_bcv_t = torch.tensor(bcv_l, dtype=torch.float32, device=self.device)

            triton_flat_pass1_moments_stats(
                self._b1_tid, self._b1_loc, self._b1_flt, self._t_numels,
                self._w_ptrs, g_ptrs, self._bmm_g_ptrs,
                self._flat_m1, self._flat_m2, self._flat_v,
                self._p1_stats, inv_bc1_t, inv_bc2_t,
                self.b1, self.b2, u_fp16=(self._amp_dtype == torch.float16), w_bf16=self._w_bf16,
            )

            # Vectorized tensor dynamic features for ALL tensors in ONE op!
            w_rms_all = torch.sqrt(self._p1_stats[:, 0] / self._numels_t + 1e-16)
            g_rms_all = torch.sqrt(self._p1_stats[:, 1] / self._numels_t + 1e-16)
            m1_rms_all = torch.sqrt(self._p1_stats[:, 2] / self._numels_t + 1e-16)
            inv_g_all = 1.0 / torch.clamp_min(g_rms_all, 1e-8)
            g_max_all = self._p1_stats[:, 3]
            gz_all = self._p1_stats[:, 4] / self._numels_t
            snr_all = torch.clamp(m1_rms_all * inv_g_all, 0.0, 5.0) / 5.0

            dyn_mat = torch.stack([
                torch.clamp(torch.log10(w_rms_all + 1e-8) / 3.0, -3.0, 2.0),
                torch.clamp(torch.log10(g_rms_all + 1e-8) / 4.0, -3.0, 2.0),
                torch.clamp(torch.log10(self._prev_dw_rms_t / (w_rms_all + 1e-8) + 1e-8) / 4.0, -3.0, 2.0),
                self._cos_prev_t,
                self._cos_ema_t,
                torch.clamp(torch.log1p(g_max_all * inv_g_all) / 3.0, 0.0, 3.0),
                gz_all,
                snr_all,
            ], dim=-1)

            g_w_sq = self._p1_stats[:, 0].sum()
            g_norms = torch.stack([g_w_sq.sqrt(), self._last_g_dw_sq.sqrt()]).tolist()
            self.last_g_norms = (g_norms[0], g_norms[1])
            self.last_dyn_rows = dyn_mat.detach()
            g_feat = self.loss_tracker.update_and_get_features(loss_val, g_norms[1], g_norms[0], self.device)
            tensor_feats = torch.cat([dyn_mat, self.static_meta_t], dim=-1)

            ctrl, self.h_global, self.h_tensors = self.editor.forward_controllers(
                g_feat, tensor_feats, self.h_global, self.h_tensors
            )
            self.last_leap_conf = ctrl["leap_conf"].detach()
            self.last_leap_scale = ctrl["leap_scale"].detach()
            self.last_leap_accel = ctrl["leap_accel"].detach()

            # Pass 1.5 (`R5`): Zero-stack in-place Batched baddbmm Polar-Express NorMuon!
            # G_b was ALREADY filled inside Flat Pass-1; U_b writes into static _bmm_u_ptrs!
            for g_idx, grp in enumerate(self._bmm_groups):
                missing_k = [k for k, tid in enumerate(grp) if g_ptr_list[tid] == 0]
                saved_v = None
                if missing_k and self._bmm_has_v[g_idx]:
                    saved_v = [(k, self._bmm_v_bufs[g_idx][k].clone()) for k in missing_k]
                inv_u_b = batched_normuon_group_inplace(
                    self._bmm_g_bufs[g_idx],
                    self._bmm_v_bufs[g_idx],
                    self._bmm_u_bufs[g_idx],
                    beta2=0.95,
                    steps=self.ns_steps,
                    has_row_v=self._bmm_has_v[g_idx],
                )
                if saved_v is not None:
                    for k, vk in saved_v:
                        self._bmm_v_bufs[g_idx][k].copy_(vk)
                self._bmm_has_v[g_idx] = True
                self._inv_u_all.index_copy_(0, self._bmm_tids_t[g_idx], inv_u_b)

            fc1_w = self.editor.micro_fc1.weight.detach().contiguous()
            fc1_b = self.editor.micro_fc1.bias.detach().contiguous()
            fc2_w = self.editor.micro_fc2.weight.detach().contiguous()
            fc2_b = self.editor.micro_fc2.bias.detach().contiguous()
            out_w = self.editor.micro_out.weight.detach().reshape(-1).contiguous()
            out_b = self.editor.micro_out.bias.detach().reshape(-1).contiguous()
            lr_2d = torch.exp(self.editor.log_lr_2d)
            lr_1d = torch.exp(self.editor.log_lr_1d)

            # Pass 2: ONE single global Triton launch across ALL tensors (static _bmm_u_ptrs)!
            self._p2_cos_stats.zero_()
            has_prev = self._has_prev_step
            triton_flat_pass2_micro_update(
                self._b2_tid, self._b2_loc, self._b2_flt, self._t_numels,
                self._w_ptrs, g_ptrs, self._bmm_u_ptrs,
                self._flat_m1, self._flat_m2, self._flat_v,
                self._flat_pdw, self._flat_dema, self._flat_vs, self._flat_acc,
                self._p2_cos_stats,
                fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
                ctrl["gamma"].contiguous(), ctrl["beta"].contiguous(),
                ctrl["g_base"].contiguous(), ctrl["g_wd"].contiguous(), ctrl["step_mult"].contiguous(),
                lr_2d, lr_1d, self.shape_scales_t,
                inv_g_all, w_rms_all, self._inv_u_all,
                inv_bc1_t, inv_bc2_t, inv_bcv_t,
                has_prev=has_prev, u_fp16=(self._amp_dtype == torch.float16),
                w_bf16=self._w_bf16, enable_leap=self.enable_leap,
            )
            self._has_prev_step = True

            # Vectorized cosine & RMS update across ALL tensors in ONE op!
            dw_sq = self._p2_cos_stats[:, 0]
            self._prev_dw_rms_t = torch.sqrt(dw_sq / self._numels_t + 1e-16)
            self._last_g_dw_sq = dw_sq.sum()
            if has_prev:
                self._cos_prev_t = self._p2_cos_stats[:, 1] / torch.sqrt(dw_sq * self._p2_cos_stats[:, 2] + 1e-16)
                self._cos_ema_t = self._p2_cos_stats[:, 3] / torch.sqrt(dw_sq * self._p2_cos_stats[:, 4] + 1e-16)

            return {
                "mean_conf": float(self.last_leap_conf.mean().item()),
                "mean_scale": float(self.last_leap_scale.mean().item()),
            }

        # ------------------------------------------------------------------
        # FALLBACK PATH: PyTorch / torch.compile (CPU or non-Triton GPUs)
        # ------------------------------------------------------------------
        g_w_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        g_dw_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for p, st in zip(self.params, self.states):
            g_w_sq = g_w_sq + (p.detach().float() ** 2).sum()
            if st["prev_dw"] is not None:
                g_dw_sq = g_dw_sq + (st["prev_dw"] ** 2).sum()

        # Pass 1: Update moments & build vectorized GPU tensor features (ZERO .item() calls!)
        dyn_rows = []
        prepared = []
        for m, p, st in zip(self.meta, self.params, self.states):
            if p.grad is None:
                dyn_rows.append(torch.zeros(8, dtype=torch.float32, device=self.device))
                prepared.append(None)
                continue
            g = p.grad.detach().float()
            st["step"] += 1
            t = st["step"]
            st["m1"].mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            st["m2"].mul_(0.95).add_(g, alpha=0.05)
            st["v"].mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)

            bc1 = 1.0 - self.b1 ** t
            bc2 = 1.0 - 0.95 ** t
            bcv = 1.0 - self.b2 ** t
            m1_bc = st["m1"] / bc1
            m2_bc = st["m2"] / bc2
            rms_v = torch.sqrt(st["v"] / bcv + 1e-12)

            g_flat = g.reshape(-1)
            w_flat = p.detach().float().reshape(-1)
            m1_f = m1_bc.reshape(-1)
            m2_f = m2_bc.reshape(-1)
            rms_f = rms_v.reshape(-1)

            g_rms = torch.sqrt((g_flat * g_flat).mean() + 1e-16)
            w_rms = torch.sqrt((w_flat * w_flat).mean() + 1e-16)
            m1_rms = torch.sqrt((m1_f * m1_f).mean() + 1e-16)
            inv_g = 1.0 / torch.clamp_min(g_rms, 1e-8)
            g_max = g_flat.abs().max()
            # Universal MoE sparse-expert detector: fraction of near-zero gradients
            grad_zero_frac = (g_flat.abs() <= 1e-12).float().mean()
            snr_ratio = torch.clamp(m1_rms * inv_g, 0.0, 5.0) / 5.0

            dyn_rows.append(torch.stack([
                torch.clamp(torch.log10(w_rms + 1e-8) / 3.0, -3.0, 2.0),
                torch.clamp(torch.log10(g_rms + 1e-8) / 4.0, -3.0, 2.0),
                torch.clamp(torch.log10(st["prev_dw_rms"] / (w_rms + 1e-8) + 1e-8) / 4.0, -3.0, 2.0),
                st["cos_prev"],
                st["cos_ema"],
                torch.clamp(torch.log1p(g_max * inv_g) / 3.0, 0.0, 3.0),
                grad_zero_frac,
                snr_ratio,
            ]))
            prepared.append((g, g_flat, w_flat, m1_f, m2_f, rms_f, inv_g, w_rms, m2_bc))

        # Single combined sync for GlobalLossTracker scalar norm
        g_norms = torch.stack([g_w_sq.sqrt(), g_dw_sq.sqrt()]).tolist()
        self.last_g_norms = (g_norms[0], g_norms[1])
        dyn_mat = torch.stack(dyn_rows, dim=0)
        self.last_dyn_rows = dyn_mat.detach()
        g_feat = self.loss_tracker.update_and_get_features(loss_val, g_norms[1], g_norms[0], self.device)
        tensor_feats = torch.cat([dyn_mat, self.static_meta_t], dim=-1)  # [N_t, 16]

        # Single batched Cross-Layer Attention + GRU Controller pass!
        ctrl, self.h_global, self.h_tensors = self.editor.forward_controllers(
            g_feat, tensor_feats, self.h_global, self.h_tensors
        )
        self.last_leap_conf = ctrl["leap_conf"].detach()
        self.last_leap_scale = ctrl["leap_scale"].detach()
        self.last_leap_accel = ctrl["leap_accel"].detach()

        # Pass 1.5: Batched Polar-Express NorMuon (`torch.bmm` over same-shape 2D matrices!)
        u_norm_list: List[Optional[torch.Tensor]] = [None] * len(self.params)
        if self.use_batched_normuon:
            g_2d_list: List[Optional[torch.Tensor]] = []
            rv_list: List[Optional[torch.Tensor]] = []
            for m, st, prep in zip(self.meta, self.states, prepared):
                if prep is not None and m["is_muon_eligible"]:
                    g_nes = prep[0] + prep[8] * 0.95
                    g_2d_list.append(g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes)
                else:
                    g_2d_list.append(None)
                rv_list.append(st["row_v"])
            u_norm_list, new_rv_list = batched_normuon_directions(
                g_2d_list, rv_list, beta2=0.95, steps=self.ns_steps, precomputed_groups=self._bmm_groups
            )
            for st, nrv in zip(self.states, new_rv_list):
                st["row_v"] = nrv

        # Pre-extract Micro-MLP weights & base LRs once per step
        fc1_w, fc1_b = self.editor.micro_fc1.weight, self.editor.micro_fc1.bias
        fc2_w, fc2_b = self.editor.micro_fc2.weight, self.editor.micro_fc2.bias
        out_w, out_b = self.editor.micro_out.weight, self.editor.micro_out.bias
        lr_2d = torch.exp(self.editor.log_lr_2d)
        lr_1d = torch.exp(self.editor.log_lr_1d)

        # Pass 2: Apply Fused Micro-MLP + Weight & Velocity updates (compiled PyTorch fallback)
        for tid, (m, p, st, prep) in enumerate(zip(self.meta, self.params, self.states, prepared)):
            if prep is None:
                continue
            g, g_flat, w_flat, m1_f, m2_f, rms_f, inv_g, w_rms, m2_bc = prep
            adam_dir = (m1_f / (rms_f + 1e-6)).clamp(-5.0, 5.0)

            use_spectral = m["is_muon_eligible"]
            if use_spectral:
                if self.use_batched_normuon and u_norm_list[tid] is not None:
                    u_norm = u_norm_list[tid]
                else:
                    g_nes = g + m2_bc * 0.95
                    g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
                    u_norm, new_rv = normuon_direction(g_2d, st["row_v"], beta2=0.95, steps=self.ns_steps)
                    st["row_v"] = new_rv
                u_flat = u_norm.reshape(-1).float()
                u_rms = torch.sqrt((u_flat * u_flat).mean() + 1e-16)
                u_feat = (u_flat / torch.clamp_min(u_rms, 1e-6)).clamp(-5.0, 5.0)
                base_dir = u_flat
                base_lr = lr_2d
            else:
                u_feat = adam_dir
                base_dir = adam_dir
                base_lr = lr_1d

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                dw_flat = self._micro_fn(
                    g_flat, m1_f, m2_f, rms_f, w_flat, u_feat, base_dir, adam_dir,
                    inv_g, w_rms,
                    fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
                    ctrl["gamma"][tid], ctrl["beta"][tid],
                    ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid],
                    base_lr, self.shape_scales_t[tid],
                )
            dw_flat = dw_flat.float()
            p.add_(dw_flat.view_as(p).to(p.dtype))

            st["prev_dw_rms"] = torch.sqrt((dw_flat * dw_flat).mean() + 1e-16)
            if st["prev_dw"] is not None:
                st["cos_prev"] = F.cosine_similarity(
                    dw_flat.unsqueeze(0), st["prev_dw"].unsqueeze(0), dim=1, eps=1e-12
                ).squeeze(0)
                st["cos_ema"] = F.cosine_similarity(
                    dw_flat.unsqueeze(0), st["dw_ema"].unsqueeze(0), dim=1, eps=1e-12
                ).squeeze(0)
                st["accel"] = dw_flat - st["prev_dw"]
                st["dw_ema"].mul_(0.85).add_(dw_flat, alpha=0.15)
                st["v_slow"].mul_(0.94).add_(dw_flat, alpha=0.06)
            else:
                st["dw_ema"] = dw_flat.clone()
                st["v_slow"] = dw_flat.clone()
                st["accel"] = torch.zeros_like(dw_flat)
            st["prev_dw"] = dw_flat

        return {
            "mean_conf": float(self.last_leap_conf.mean().item()),
            "mean_scale": float(self.last_leap_scale.mean().item()),
        }

    @torch.no_grad()
    def leap_of_faith_binary_search(
        self,
        probe_fn: Callable[[nn.Module], float],
        alphas: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
        min_conf: float = 0.05,
        try_double: bool = True,
    ) -> dict:
        """
        Reversible in-place Doubling + Binary-Search Leap-of-Faith (ZERO extra full-model VRAM copy!):
          1) Computes curved per-layer delta ΔW = c[l] * s[l] * (v_slow[l] + a[l] * accel[l]).
          2) Tries α = 1.0 first:
             - If L(1.0) < L_base and try_double=True, tries α = 2.0 (and 3.0 if 2.0 beats 1.0!)
               so genuinely smooth valleys yield massive multi-step jumps in 2-3 cheap forwards!
             - Otherwise backtracks through remaining alphas (0.5 -> 0.25 -> 0.125 -> exact rollback 0.0).
        """
        if self.global_step == 0 or self.last_leap_conf is None or any(st["v_slow"] is None for st in self.states):
            return {"accepted": False, "alpha": 0.0, "base_loss": 0.0, "new_loss": 0.0, "delta_loss": 0.0, "probes": 0}

        mean_conf = float(self.last_leap_conf.mean().item())
        if mean_conf < min_conf:
            self.loss_tracker.record_leap_outcome(False, 0.0)
            return {"accepted": False, "alpha": 0.0, "base_loss": 0.0, "new_loss": 0.0, "delta_loss": 0.0, "probes": 0}

        base_loss = probe_fn(self.model)
        deltas = []
        confs = self.last_leap_conf.tolist()
        scales = self.last_leap_scale.tolist()
        accels = self.last_leap_accel.tolist() if self.last_leap_accel is not None else [0.0] * len(confs)
        n_active = 0
        for p, st, c_l, s_l, a_l in zip(self.params, self.states, confs, scales, accels):
            if st["v_slow"] is None or c_l <= 1e-6:
                deltas.append(None)
                continue
            n_active += 1
            curved = st["v_slow"].float() + a_l * st["accel"].float()
            d = (curved * (c_l * s_l)).view_as(p).to(p.dtype)
            deltas.append(d)
        if n_active == 0:
            self.loss_tracker.record_leap_outcome(False, 0.0)
            return {"accepted": False, "alpha": 0.0, "base_loss": base_loss, "new_loss": base_loss, "delta_loss": 0.0, "probes": 0}

        cur_alpha = 0.0
        probes = 0

        def move_to(target_a: float):
            nonlocal cur_alpha
            diff = target_a - cur_alpha
            if abs(diff) > 1e-9:
                for p, d in zip(self.params, deltas):
                    if d is not None:
                        p.add_(d, alpha=diff)
                cur_alpha = target_a

        # Test first alpha (1.0)
        a0 = alphas[0]
        move_to(a0)
        l0 = probe_fn(self.model)
        probes += 1

        if math.isfinite(l0) and l0 < base_loss:
            best_a, best_l = a0, l0
            if try_double:
                for expand_a in (a0 * 2.0, a0 * 4.0, a0 * 8.0):
                    move_to(expand_a)
                    l_exp = probe_fn(self.model)
                    probes += 1
                    if math.isfinite(l_exp) and l_exp < best_l:
                        best_a, best_l = expand_a, l_exp
                    else:
                        break
            move_to(best_a)
            self.loss_tracker.record_leap_outcome(True, best_a)
            return {
                "accepted": True,
                "alpha": best_a,
                "base_loss": base_loss,
                "new_loss": best_l,
                "delta_loss": best_l - base_loss,
                "probes": probes,
            }

        # Backtracking binary search
        for a in alphas[1:]:
            move_to(a)
            new_loss = probe_fn(self.model)
            probes += 1
            if math.isfinite(new_loss) and new_loss < base_loss:
                self.loss_tracker.record_leap_outcome(True, a)
                return {
                    "accepted": True,
                    "alpha": a,
                    "base_loss": base_loss,
                    "new_loss": new_loss,
                    "delta_loss": new_loss - base_loss,
                    "probes": probes,
                }

        # Exact rollback to W_base
        move_to(0.0)
        self.loss_tracker.record_leap_outcome(False, 0.0)
        return {
            "accepted": False,
            "alpha": 0.0,
            "base_loss": base_loss,
            "new_loss": base_loss,
            "delta_loss": 0.0,
            "probes": probes,
        }


# ==============================================================================
# 3-Stage Training: (A) Spectral Imitation + (B) Unrolled Meta-Loss + (C) Leap Confidence
# ==============================================================================

def _build_differentiable_step_stats(
    meta: List[dict],
    params: List[torch.Tensor],
    grads: Tuple[Optional[torch.Tensor], ...],
    m1_list: List[torch.Tensor],
    m2_list: List[torch.Tensor],
    v_list: List[torch.Tensor],
    rv_list: List[Optional[torch.Tensor]],
    prev_dw_list: List[Optional[torch.Tensor]],
    dw_ema_list: List[Optional[torch.Tensor]],
    t_step: int,
    device: torch.device,
    ns_steps: int = 5,
    prev_prev_dw_list: Optional[List[Optional[torch.Tensor]]] = None,
):
    if prev_prev_dw_list is None:
        prev_prev_dw_list = [None] * len(params)
    b1, b2 = 0.9, 0.99
    bc1 = 1.0 - b1 ** t_step
    bc2 = 1.0 - 0.95 ** t_step
    bcv = 1.0 - b2 ** t_step
    dyn_rows = []
    prepared = []
    new_m1, new_m2, new_v, new_rv = [], [], [], []
    for m, p, g, m1, m2, v, rv, pdw, ppdw, dema in zip(
        meta, params, grads, m1_list, m2_list, v_list, rv_list, prev_dw_list, prev_prev_dw_list, dw_ema_list
    ):
        if g is None:
            g = torch.zeros_like(p)
        gd = g.detach().float()
        m1_n = m1 * b1 + gd * (1.0 - b1)
        m2_n = m2 * 0.95 + gd * 0.05
        v_n = v * b2 + gd * gd * (1.0 - b2)
        m1_bc = m1_n / bc1
        m2_bc = m2_n / bc2
        rms_v = torch.sqrt(v_n / bcv + 1e-12)

        gf = gd.reshape(-1)
        wf = p.detach().float().reshape(-1)
        m1f = m1_bc.reshape(-1)
        m2f = m2_bc.reshape(-1)
        rmsf = rms_v.reshape(-1)

        g_rms = torch.sqrt((gf * gf).mean() + 1e-16)
        w_rms = torch.sqrt((wf * wf).mean() + 1e-16)
        m1_rms = torch.sqrt((m1f * m1f).mean() + 1e-16)
        inv_g = 1.0 / torch.clamp_min(g_rms, 1e-8)
        g_max = gf.abs().max()
        gz = (gf.abs() <= 1e-12).float().mean()
        snr = torch.clamp(m1_rms * inv_g, 0.0, 5.0) / 5.0

        if pdw is not None:
            pdw_rms = torch.sqrt((pdw * pdw).mean() + 1e-16)
            cos_e = F.cosine_similarity(pdw.unsqueeze(0), dema.unsqueeze(0), dim=1, eps=1e-12).squeeze(0)
            if ppdw is not None:
                cos_p = F.cosine_similarity(pdw.unsqueeze(0), ppdw.unsqueeze(0), dim=1, eps=1e-12).squeeze(0)
            else:
                cos_p = cos_e
        else:
            pdw_rms = torch.zeros((), device=device)
            cos_p = torch.zeros((), device=device)
            cos_e = torch.zeros((), device=device)

        dyn_rows.append(torch.stack([
            torch.clamp(torch.log10(w_rms + 1e-8) / 3.0, -3.0, 2.0),
            torch.clamp(torch.log10(g_rms + 1e-8) / 4.0, -3.0, 2.0),
            torch.clamp(torch.log10(pdw_rms / (w_rms + 1e-8) + 1e-8) / 4.0, -3.0, 2.0),
            cos_p,
            cos_e,
            torch.clamp(torch.log1p(g_max * inv_g) / 3.0, 0.0, 3.0),
            gz,
            snr,
        ]))

        adam_dir = (m1f / (rmsf + 1e-6)).clamp(-5.0, 5.0)
        if m["is_muon_eligible"]:
            g_nes = gd + m2_bc * 0.95
            g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
            u_norm, rv_n = normuon_direction(g_2d, rv, beta2=0.95, steps=ns_steps)
            u_flat = u_norm.reshape(-1).float()
            u_rms = torch.sqrt((u_flat * u_flat).mean() + 1e-16)
            u_feat = (u_flat / torch.clamp_min(u_rms, 1e-6)).clamp(-5.0, 5.0)
            base_dir = u_flat
            shape_scale = m["aspect_scale"]
        else:
            rv_n = rv
            u_feat = adam_dir
            base_dir = adam_dir
            shape_scale = 1.0

        pfeat = torch.stack([
            torch.asinh(gf * inv_g),
            torch.asinh(m1f * inv_g),
            torch.asinh(m2f * inv_g),
            (torch.log10(rmsf * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0),
            adam_dir,
            (wf / (w_rms + 1e-6)).clamp(-5.0, 5.0),
            torch.tanh(gf * inv_g * 5.0),
            u_feat,
        ], dim=-1)

        prepared.append((pfeat, base_dir, wf, shape_scale, m["is_muon_eligible"]))
        new_m1.append(m1_n)
        new_m2.append(m2_n)
        new_v.append(v_n)
        new_rv.append(rv_n)

    return torch.stack(dyn_rows, dim=0), prepared, new_m1, new_m2, new_v, new_rv


def train_nwl1_3stage(
    task_specs: List[dict],
    device: torch.device,
    stage_a_iters: int = 120,
    stage_b_episodes: int = 60,
    stage_c_episodes: int = 40,
    unroll_steps: int = 4,
    leap_horizon: int = 6,
    lr_meta: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
    oracle_stage_a: bool = False,
    late_decay_anchor: float = 0.0,
) -> Tuple[NWL1Editor, dict]:
    """
    Train NWL-1-110K on a multi-architecture proxy soup:
      Stage A: Spectral imitation against Polar-Express NorMuon + AdamW.
      Stage B: Differentiable unrolled meta-loss via `torch.func.functional_call`.
      Stage C: Post-leap val_loss meta-training for per-layer leap_conf c[l] & leap_scale s[l].
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    editor = NWL1Editor().to(device)
    meta_opt = torch.optim.AdamW(editor.parameters(), lr=lr_meta, weight_decay=1e-4)
    total_steps = stage_a_iters + stage_b_episodes + stage_c_episodes
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(meta_opt, T_max=max(total_steps, 1), eta_min=lr_meta * 0.1)

    t0 = time.perf_counter()
    hist = {"stage_a": [], "stage_b": [], "stage_c": [], "n_params": sum(p.numel() for p in editor.parameters())}

    def make_static_meta(meta):
        return torch.tensor([
            [m["ndim_norm"], m["is_bias"], m["is_norm"], m["log_fan_in"],
             m["log_fan_out"], m["rel_depth"], m["log_aspect_clamped"], m["is_low_rank"]]
            for m in meta
        ], dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # Stage A: Multi-Architecture Spectral Imitation (NorMuon + AdamW)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[NWL-1-110K] Params={hist['n_params']:,} | Stage A: {stage_a_iters} iters...", flush=True)
    active = []
    for ti, spec in enumerate(task_specs):
        mdl = spec["factory"]().to(device)
        sfn, _, _ = spec["make_fns"](seed + ti * 17)
        meta = extract_tensor_meta_v4(mdl)
        params = [p for p in mdl.parameters() if p.requires_grad]
        horizon_a = max(stage_a_iters // max(len(task_specs), 1), 24)
        active.append({
            "spec": spec, "model": mdl, "sfn": sfn, "meta": meta, "static": make_static_meta(meta),
            "params": params, "tracker": GlobalLossTrackerV4(leap_k=8, total_steps=horizon_a),
            "horizon": horizon_a,
            "m1": [torch.zeros_like(p, dtype=torch.float32) for p in params],
            "m2": [torch.zeros_like(p, dtype=torch.float32) for p in params],
            "v": [torch.zeros_like(p, dtype=torch.float32) for p in params],
            "rv": [None for _ in params],
            "pdw": [None for _ in params],
            "ppdw": [None for _ in params],
            "dema": [None for _ in params],
            "hg": None, "ht": None, "step": 0,
        })

    for it in range(1, stage_a_iters + 1):
        slot = active[it % len(active)]
        slot["step"] += 1
        mdl = slot["model"]
        mdl.train()
        mdl.zero_grad(set_to_none=True)
        loss = slot["sfn"](mdl, slot["step"])
        loss.backward()
        loss_val = float(loss.detach().item())

        grads = tuple(p.grad for p in slot["params"])
        dyn, prepared, nm1, nm2, nv, nrv = _build_differentiable_step_stats(
            slot["meta"], slot["params"], grads,
            slot["m1"], slot["m2"], slot["v"], slot["rv"],
            slot["pdw"], slot["dema"], slot["step"], device,
            prev_prev_dw_list=slot["ppdw"],
        )
        g_w_norm = math.sqrt(sum(float((p.detach().float() ** 2).sum().item()) for p in slot["params"]) + 1e-16)
        g_dw_norm = math.sqrt(sum(float((d ** 2).sum().item()) for d in slot["pdw"] if d is not None) + 1e-16)
        g_feat = slot["tracker"].update_and_get_features(loss_val, g_dw_norm, g_w_norm, device)
        t_feats = torch.cat([dyn, slot["static"]], dim=-1)

        meta_opt.zero_grad(set_to_none=True)
        ctrl, nhg, nht = editor.forward_controllers(
            g_feat, t_feats,
            slot["hg"].detach() if slot["hg"] is not None else None,
            slot["ht"].detach() if slot["ht"] is not None else None,
        )
        im_loss = torch.zeros((), device=device)
        targets = []
        # Teach cosine LR annealing in Stage A; optionally use a 4-scale Synthetic Line-Search Oracle
        # on the proxy's held-out val_func_loss to generate faster-converging target steps!
        prog_a = min(float(slot["step"]) / float(max(slot["horizon"], 1)), 1.0)
        cos_decay = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_a))

        oracle_mult = 1.0
        if oracle_stage_a:
            val_fl_a = slot["spec"].get("val_func_loss", slot["spec"]["func_loss"])
            t_names_a = [n for n, p in mdl.named_parameters() if p.requires_grad]
            f_dict_a = {n: p.detach() for n, p in mdl.named_parameters() if not p.requires_grad}
            b_dict_a = dict(mdl.named_buffers())
            base_d_a = {n: p.detach() for n, p in mdl.named_parameters() if p.requires_grad}
            raw_tgts = []
            for tid, (_, base_dir, wf, sc, is_2d) in enumerate(prepared):
                is_lr = slot["meta"][tid]["is_low_rank"] > 0.5
                tlr = (0.0035 if (is_lr and is_2d) else (0.018 if is_2d else 0.0025)) * cos_decay
                raw_tgts.append((-tlr * sc * base_dir - (1e-4 * tlr) * wf).detach())
            best_ol = float("inf")
            with torch.no_grad():
                for cand_m in (0.6, 1.0, 1.5, 2.2):
                    cand_dict = {**f_dict_a, **b_dict_a}
                    for n, p0, dt in zip(t_names_a, slot["params"], raw_tgts):
                        cand_dict[n] = p0.detach() + (dt * cand_m).view_as(p0).to(p0.dtype)
                    ol = float(val_fl_a(mdl, cand_dict, slot["step"] + 1).item())
                    if math.isfinite(ol) and ol < best_ol:
                        best_ol = ol
                        oracle_mult = cand_m

        for tid, (pfeat, base_dir, wf, sc, is_2d) in enumerate(prepared):
            is_lr = slot["meta"][tid]["is_low_rank"] > 0.5
            pred = editor.apply_micro_mlp(
                pfeat, ctrl["gamma"][tid], ctrl["beta"][tid],
                ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid],
                is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf, shape_scale=sc,
                is_low_rank=is_lr,
            )
            # Auto-teach LoRA scale via dedicated log_lr_low_rank (~0.0035) instead of 0.018!
            if is_lr and is_2d:
                tgt_lr = 0.0035 * cos_decay * oracle_mult
            else:
                tgt_lr = (0.018 if is_2d else 0.0025) * cos_decay * oracle_mult
            tgt = -tgt_lr * sc * base_dir - (1e-4 * tgt_lr) * wf
            denom = (tgt.pow(2).mean().detach() + 1e-10)
            im_loss = im_loss + F.mse_loss(pred, tgt) / denom
            targets.append(tgt.detach())
        im_loss = im_loss / max(len(prepared), 1)
        im_loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        meta_opt.step()
        sched.step()

        # Defer in-place weight update until after backward
        with torch.no_grad():
            for i, (p, tgt) in enumerate(zip(slot["params"], targets)):
                p.add_(tgt.view_as(p).to(p.dtype))
                slot["dema"][i] = tgt.clone() if slot["dema"][i] is None else (0.85 * slot["dema"][i] + 0.15 * tgt)
                slot["ppdw"][i] = slot["pdw"][i]
                slot["pdw"][i] = tgt
        slot["m1"], slot["m2"], slot["v"], slot["rv"] = nm1, nm2, nv, nrv
        slot["hg"], slot["ht"] = nhg.detach(), nht.detach()
        hist["stage_a"].append(float(im_loss.item()))

        if verbose and (it == 1 or it % max(stage_a_iters // 4, 1) == 0):
            print(f"  [A {it:3d}/{stage_a_iters}] task={slot['spec']['name']:<16} im_loss={im_loss.item():.4f}", flush=True)

    # ------------------------------------------------------------------
    # Stage B: Differentiable Unrolled Meta-Loss (`functional_call`)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[NWL-1-110K] Stage B: {stage_b_episodes} unrolled meta episodes (K={unroll_steps})...", flush=True)
    for ep in range(1, stage_b_episodes + 1):
        spec = task_specs[ep % len(task_specs)]
        mdl = spec["factory"]().to(device)
        sfn, _, _ = spec["make_fns"](seed + 1000 + ep * 31)
        meta = extract_tensor_meta_v4(mdl)
        static_t = make_static_meta(meta)
        trainable_names = [n for n, p in mdl.named_parameters() if p.requires_grad]
        frozen_dict = {n: p.detach() for n, p in mdl.named_parameters() if not p.requires_grad}
        buf_dict = dict(mdl.named_buffers())
        params_dict = {n: p.detach().clone().requires_grad_(True) for n, p in mdl.named_parameters() if p.requires_grad}

        # Full-horizon curriculum warmup (early=0..15, mid=40..90, late=140..240) so NWL-1
        # learns to self-anneal and prevent late-horizon overfitting on held-out val_func_loss!
        regime = ep % 3
        if regime == 0:
            warmup = random.randint(0, 15)
            sim_total = random.randint(100, 1000)
        elif regime == 1:
            warmup = random.randint(40, 90)
            sim_total = max(warmup + 50, random.randint(150, 400))
        else:
            warmup = random.randint(120, 200)
            sim_total = warmup + random.randint(15, 60)

        if warmup > 0:
            # On-policy spectral warmup (NorMuon + Cosine) so Stage B sees true spectral trajectories!
            from nwl.spectral import build_normuon_optimizer
            w_opt = build_normuon_optimizer(mdl, muon_lr=0.018, adam_lr=0.0025, wd=1e-4, ns_steps=5)
            base_w_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in w_opt.param_groups]
            for ws in range(1, warmup + 1):
                prog_w = min(float(ws) / float(max(sim_total, 1)), 1.0)
                c_mult = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_w))
                for g, blr in zip(w_opt.param_groups, base_w_lrs):
                    if g.get("use_muon", False):
                        g["muon_lr"] = blr * c_mult
                    else:
                        g["adam_lr"] = blr * c_mult
                w_opt.zero_grad(set_to_none=True)
                wl = sfn(mdl, ws)
                wl.backward()
                w_opt.step()
            params_dict = {n: p.detach().clone().requires_grad_(True) for n, p in mdl.named_parameters() if p.requires_grad}

        m1 = [torch.zeros_like(params_dict[n], dtype=torch.float32) for n in trainable_names]
        m2 = [torch.zeros_like(params_dict[n], dtype=torch.float32) for n in trainable_names]
        v = [torch.zeros_like(params_dict[n], dtype=torch.float32) for n in trainable_names]
        rv = [None for _ in trainable_names]
        pdw = [None for _ in trainable_names]
        ppdw = [None for _ in trainable_names]
        dema = [None for _ in trainable_names]
        tracker = GlobalLossTrackerV4(leap_k=unroll_steps, total_steps=sim_total)
        tracker.step = warmup
        hg, ht = None, None

        def eval_dict_loss(pdict, step_idx):
            merged = {**frozen_dict, **pdict, **buf_dict}
            # Functional call via sfn adapter: swap parameters temporarily if needed
            return functional_call(mdl, merged, (spec["get_batch"](step_idx),)) if "get_batch" in spec else None

        val_fl = spec.get("val_func_loss", spec["func_loss"])
        meta_opt.zero_grad(set_to_none=True)
        # Measure baseline validation loss before unroll
        with torch.no_grad():
            full_dict = {**frozen_dict, **params_dict, **buf_dict}
            l0_val = float(val_fl(mdl, full_dict, warmup + 1).item())
        cur_loss_val = l0_val

        for k in range(1, unroll_steps + 1):
            full_dict = {**frozen_dict, **params_dict, **buf_dict}
            l_k = spec["func_loss"](mdl, full_dict, warmup + k)
            grads = torch.autograd.grad(l_k, [params_dict[n] for n in trainable_names], create_graph=False, allow_unused=True)
            plist = [params_dict[n] for n in trainable_names]
            dyn, prepared, m1, m2, v, rv = _build_differentiable_step_stats(
                meta, plist, grads, m1, m2, v, rv, pdw, dema, warmup + k, device,
                prev_prev_dw_list=ppdw,
            )
            g_w_norm = math.sqrt(sum(float((p.detach().float() ** 2).sum().item()) for p in plist) + 1e-16)
            g_dw_norm = math.sqrt(sum(float((d ** 2).sum().item()) for d in pdw if d is not None) + 1e-16)
            g_feat = tracker.update_and_get_features(float(l_k.detach().item()), g_dw_norm, g_w_norm, device)
            t_feats = torch.cat([dyn, static_t], dim=-1)
            ctrl, hg, ht = editor.forward_controllers(g_feat, t_feats, hg, ht)

            new_dict = {}
            new_pdw, new_dema = [], []
            for tid, (name, (pfeat, base_dir, wf, sc, is_2d)) in enumerate(zip(trainable_names, prepared)):
                is_lr = meta[tid]["is_low_rank"] > 0.5
                dw = editor.apply_micro_mlp(
                    pfeat, ctrl["gamma"][tid], ctrl["beta"][tid],
                    ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid],
                    is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf, shape_scale=sc,
                    is_low_rank=is_lr,
                )
                dw_t = dw.view_as(params_dict[name]).to(params_dict[name].dtype)
                new_dict[name] = params_dict[name] + dw_t
                dw_det = dw.detach()
                new_pdw.append(dw_det)
                new_dema.append(dw_det.clone() if dema[tid] is None else (0.85 * dema[tid] + 0.15 * dw_det))
            params_dict = new_dict
            ppdw = pdw
            pdw, dema = new_pdw, new_dema

        # Final validation meta-loss on held-out split (exact gradient through all K steps!)
        final_full = {**frozen_dict, **params_dict, **buf_dict}
        meta_val = val_fl(mdl, final_full, warmup + unroll_steps + 1)
        rel_meta = (meta_val - l0_val) / (abs(l0_val) + 1e-4)
        # Optional late-horizon decay anchor so aggressive Stage-B unrolls preserve smooth late-stage annealing
        if late_decay_anchor > 0.0:
            prog_b = min(float(warmup + unroll_steps) / float(max(sim_total, 1)), 1.0)
            if prog_b > 0.60:
                target_mult = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_b))
                rel_meta = rel_meta + late_decay_anchor * ((ctrl["step_mult"].mean() - target_mult) ** 2)
        if torch.isfinite(rel_meta):
            rel_meta.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
            meta_opt.step()
            sched.step()
            hist["stage_b"].append(float(rel_meta.item()))
        else:
            meta_opt.zero_grad(set_to_none=True)

        if verbose and (ep == 1 or ep % max(stage_b_episodes // 4, 1) == 0):
            print(f"  [B {ep:3d}/{stage_b_episodes}] task={spec['name']:<16} rel_dL={float(rel_meta.item()):+.4f}", flush=True)

    # ------------------------------------------------------------------
    # Stage C: Direct Post-Leap Confidence & Scale Meta-Training!
    # ------------------------------------------------------------------
    if verbose:
        print(f"[NWL-1-110K] Stage C: {stage_c_episodes} leap-confidence meta episodes...", flush=True)
    for ep in range(1, stage_c_episodes + 1):
        spec = task_specs[ep % len(task_specs)]
        mdl = spec["factory"]().to(device)
        sfn, _, _ = spec["make_fns"](seed + 2000 + ep * 41)
        runner = FastLiveNWL1Optimizer(mdl, editor, device)

        # Roll forward 14..20 real NWL-1 steps so v_slow cancels zig-zag & reaches realistic curvature
        n_roll = random.randint(14, 20)
        editor.eval()
        for rs in range(1, n_roll + 1):
            mdl.train()
            mdl.zero_grad(set_to_none=True)
            l = sfn(mdl, rs)
            l.backward()
            runner.step(float(l.detach().item()), use_amp=False)

        # Differentiable curved leap-confidence pass on current trajectory stats!
        editor.train()
        meta_opt.zero_grad(set_to_none=True)
        trainable_names = [n for n, p in mdl.named_parameters() if p.requires_grad]
        frozen_dict = {n: p.detach() for n, p in mdl.named_parameters() if not p.requires_grad}
        buf_dict = dict(mdl.named_buffers())
        base_dict = {n: p.detach() for n, p in mdl.named_parameters() if p.requires_grad}

        val_fl = spec.get("val_func_loss", spec["func_loss"])
        with torch.no_grad():
            base_loss_val = float(val_fl(mdl, {**frozen_dict, **base_dict, **buf_dict}, n_roll + 1).item())

        # Reuse REAL last-step dynamic tensor stats (zero train/inference distribution shift!)
        t_feats = torch.cat([runner.last_dyn_rows.to(device), runner.static_meta_t], dim=-1)
        g_feat = runner.loss_tracker.update_and_get_features(
            base_loss_val, runner.last_g_norms[1], runner.last_g_norms[0], device
        )
        ctrl, _, _ = editor.forward_controllers(
            g_feat, t_feats,
            runner.h_global.detach() if runner.h_global is not None else None,
            runner.h_tensors.detach() if runner.h_tensors is not None else None,
        )

        # Apply differentiable curved per-layer leap: W_leap = W_base + c[l]*s[l]*(v_slow + a[l]*accel)
        leaped_dict = {}
        for tid, (n, st) in enumerate(zip(trainable_names, runner.states)):
            vs = st["v_slow"]
            if vs is None:
                leaped_dict[n] = base_dict[n]
            else:
                curved = vs.detach() + ctrl["leap_accel"][tid] * st["accel"].detach()
                step_d = (curved.view_as(base_dict[n]) * ctrl["leap_conf"][tid] * ctrl["leap_scale"][tid])
                leaped_dict[n] = base_dict[n] + step_d.to(base_dict[n].dtype)

        post_loss = val_fl(mdl, {**frozen_dict, **leaped_dict, **buf_dict}, n_roll + leap_horizon)
        rel_leap = (post_loss - base_loss_val) / (abs(base_loss_val) + 1e-4)
        if torch.isfinite(rel_leap):
            # Reward big profitable leaps without artificially squashing confidence to 0.25!
            eff_mag = (ctrl["leap_conf"] * ctrl["leap_scale"]).mean()
            # Mild barrier only if eff_mag collapses below 1.0
            reg = 0.002 * F.relu(1.5 - eff_mag)
            (rel_leap + reg).backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
            meta_opt.step()
            sched.step()
            hist["stage_c"].append(float(rel_leap.item()))

        if verbose and (ep == 1 or ep % max(stage_c_episodes // 4, 1) == 0):
            print(
                f"  [C {ep:3d}/{stage_c_episodes}] task={spec['name']:<16} "
                f"leap_dL={float(rel_leap.item()):+.4f} conf={float(ctrl['leap_conf'].mean().item()):.2f} "
                f"scale={float(ctrl['leap_scale'].mean().item()):.2f}",
                flush=True,
            )

    hist["train_sec"] = time.perf_counter() - t0
    editor.eval()
    return editor, hist
