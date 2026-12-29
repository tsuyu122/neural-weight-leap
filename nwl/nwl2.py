"""
NWL-2 + R6 Learned Optimizer Modulator & Persistent On-Policy Pool Trainer
==========================================================================
Upgrades over NWL-1:
  1. Scaled Cross-Layer Controller (`d_tensor=192`, `2x Transformer blocks`, `6 heads`,
     `SwiGLU FFN`, `GlobalGRU 64d`) -> ~650K-800K params (~2.5-3.2 MB), still < 2.5 ms/step!
  2. Physical curvature & alignment signals (zero extra kernel launches in R6):
     - `cautious_frac`: per-tensor fraction of `g * m1 > 0` + learnable soft Cautious gate
     - `spectral_cond`: `||A0||_F / trace(A0)` from step-0 Polar Express Gram matrix
  3. True `total_steps=None` support via stagnation features (`steps_since_best`,
     `plateau_ratio`, `has_total_steps` flag).
  4. Persistent On-Policy Pool Meta-Trainer (VeLO-style): maintains live model instances
     spanning steps 0..1500 advanced 100% by NWL-2 itself, unrolled for K=8..10 steps on
     held-out validation loss (50% with `total_steps=None`).
  5. Drop-in `NWL2(torch.optim.Optimizer)` with `state_dict()`/`load_state_dict()`.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
import os
import random
import time
import warnings
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.func import functional_call

from nwl.nwl1 import extract_tensor_meta_v4
from nwl.spectral import build_normuon_optimizer, normuon_direction
from nwl.triton_fused import HAS_TRITON, build_flat_block_map
import nwl.triton_r6 as _r6
from nwl.triton_r6 import (
    R6_P2_BLOCK,
    batched_normuon_group_inplace_r6,
    triton_r6_flat_pass1,
    triton_r6_flat_pass2,
)

N_GLOBAL_F_V2 = 16
N_TENSOR_F_V2 = 18  # 16 from v4 + [cautious_frac, spectral_cond]
N_PARAM_F_V2 = 8    # [g_enc, m1_enc, m2_enc, log_rms_g, adam_dir, w_norm, sign_g, u_normuon]


@dataclass
class NWL2Config:
    h_global: int = 64
    d_tensor: int = 192
    n_blocks: int = 2
    n_heads: int = 6
    h_micro: int = 12
    use_cautious: bool = False
    use_spectral_cond: bool = True
    scale_invariant_meta: bool = False  # True in NWL-2.2+: zeros raw log_fan_in/out to prevent OOD width shrinkage
    scale_corr: bool = False            # True in NWL-2.6+: scales Micro-MLP corr by base_dir RMS & zeroes 2D bias!
    max_wd: float = 0.004               # Cap for learned decoupled weight decay (NWL-2.7+: 0.08 matches wd=0.05)
    wd_init_bias: float = -4.0          # Logit bias for g_wd sigmoid (init ~0.018*max_wd at -4.0)
    init_lr_2d: float = 0.018
    init_lr_low_rank: float = 0.0035
    init_lr_1d: float = 0.0025

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NWL2Config":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


# ==============================================================================
# 1. Global Tracker v2 (with genuine `total_steps=None` stagnation signals)
# ==============================================================================

class GlobalLossTrackerV2:
    def __init__(self, total_steps: Optional[int] = None):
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
        self.steps_since_best: int = 0

    def to_dict(self) -> dict:
        return {
            "total_steps": self.total_steps,
            "step": self.step,
            "ema_short": self.ema_short,
            "ema_long": self.ema_long,
            "prev_loss": self.prev_loss,
            "vel_ema": self.vel_ema,
            "prev_rel_vel": self.prev_rel_vel,
            "var_ema": self.var_ema,
            "best_loss": self.best_loss,
            "steps_since_best": self.steps_since_best,
        }

    def load_dict(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)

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
            self.steps_since_best = 0
            rel_vel = 0.0
            rel_accel = 0.0
        else:
            denom = abs(self.ema_long) + 1e-6
            rel_vel = (loss_val - self.prev_loss) / denom
            rel_accel = rel_vel - self.prev_rel_vel
            diff_sq = (rel_vel - self.vel_ema) ** 2
            self.vel_ema = 0.8 * self.vel_ema + 0.2 * rel_vel
            self.var_ema = 0.9 * self.var_ema + 0.1 * diff_sq
            self.ema_short = 0.5 * self.ema_short + 0.5 * loss_val
            self.ema_long = 0.92 * self.ema_long + 0.08 * loss_val
            if loss_val < self.best_loss - 1e-4:
                self.best_loss = loss_val
                self.steps_since_best = 0
            else:
                self.steps_since_best += 1
            self.prev_loss = loss_val
            self.prev_rel_vel = rel_vel

        self.step += 1
        r_short = max(min((loss_val / (abs(self.ema_short) + 1e-6)) - 1.0, 2.0), -2.0)
        r_long = max(min((loss_val / (abs(self.ema_long) + 1e-6)) - 1.0, 2.0), -2.0)
        loss_snr = max(min(self.vel_ema / (math.sqrt(self.var_ema) + 1e-5), 5.0), -5.0)
        log1p_loss = min(math.log1p(max(loss_val, 0.0)) / 3.0, 3.0)
        gap_best = max(min((loss_val - self.best_loss) / (abs(self.best_loss) + 1e-6), 2.0), -2.0)
        plateau_ratio = max(min((self.ema_short - self.best_loss) / (abs(self.best_loss) + 1e-6), 2.0), -1.0)
        stagnation = min(math.log1p(self.steps_since_best) / 5.0, 2.0)
        log_dw_w = max(min(math.log10(global_dw_norm / (global_w_norm + 1e-8) + 1e-8) / 4.0, 2.0), -3.0)
        log_step = min(math.log10(self.step + 1.0) / 4.0, 1.5)
        early = 1.0 if self.step <= 10 else 0.0

        if self.total_steps is not None and self.total_steps > 0:
            has_total = 1.0
            prog = min(float(self.step) / float(self.total_steps), 1.5)
        else:
            has_total = 0.0
            prog = 0.0

        return torch.tensor([
            r_short,
            r_long,
            max(min(rel_vel, 2.0), -2.0),
            max(min(self.vel_ema, 2.0), -2.0),
            max(min(rel_accel, 2.0), -2.0),
            loss_snr / 5.0,
            log1p_loss,
            gap_best,
            plateau_ratio,
            stagnation,
            early,
            log_dw_w,
            log_step,
            prog,
            has_total,
            min(math.sqrt(self.var_ema) * 5.0, 2.0),
        ], dtype=torch.float32, device=device)


# ==============================================================================
# 2. NWL-2 Editor Architecture (2x Cross-Layer Transformer + SwiGLU + Cautious)
# ==============================================================================

class _SwiGLUFFN(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden)
        self.w3 = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class _CrossLayerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=0.0, batch_first=True)
        # Learnable residual gate initialized small (0.15) to prevent cross-layer homogenization!
        self.attn_alpha = nn.Parameter(torch.tensor(0.15))
        self.ln2 = nn.LayerNorm(d)
        self.ffn = _SwiGLUFFN(d, int(d * 2.0))
        self.ffn_alpha = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N_t, d]
        xn = self.ln1(x).unsqueeze(0)
        ao, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + self.attn_alpha * ao.squeeze(0)
        x = x + self.ffn_alpha * self.ffn(self.ln2(x))
        return x


class NWL2Editor(nn.Module):
    """
    NWL-2 (~720K params default, ~2.8 MB in FP32):
      Level 1: GlobalGRU (64d) tracking stagnation & optional horizon progress.
      Level 2: n_blocks x Cross-Layer Transformer (d=192, SwiGLU) + TensorGRU (192d).
               Outputs FiLM (gamma, beta), g_base, g_wd, step_mult, c_gate (soft Cautious).
      Level 3: Compact FiLM ParamMicroMLP (8->12->12->1, SiLU) matching R6 registers.
    """
    def __init__(self, config: Optional[NWL2Config] = None):
        super().__init__()
        self.cfg = config or NWL2Config()
        H = self.cfg.h_micro
        D = self.cfg.d_tensor

        self.global_gru = nn.GRUCell(N_GLOBAL_F_V2, self.cfg.h_global)
        self.tensor_in = nn.Linear(self.cfg.h_global + N_TENSOR_F_V2, D)
        self.blocks = nn.ModuleList([_CrossLayerBlock(D, self.cfg.n_heads) for _ in range(self.cfg.n_blocks)])
        self.tensor_gru = nn.GRUCell(D, D)
        self.out_ln = nn.LayerNorm(D)

        # Direct skip from raw per-tensor features + global features prevents attention collapse!
        self.ctrl_head = nn.Linear(D + N_TENSOR_F_V2 + self.cfg.h_global, 2 * H + 4)
        nn.init.normal_(self.ctrl_head.weight, std=0.005)
        nn.init.zeros_(self.ctrl_head.bias)
        with torch.no_grad():
            # Initialize g_base ≈ 1.0, g_wd ≈ 1e-4, step_mult = 1.0, gentle Cautious gate ≈ 0.05
            self.ctrl_head.bias[2 * H + 0] = 0.0    # 1.0 + 0.35*tanh(0) = 1.0
            self.ctrl_head.bias[2 * H + 1] = -2.0   # sigmoid(-6.0)*0.01 ≈ 2.5e-5
            self.ctrl_head.bias[2 * H + 2] = 0.0    # exp(0) = 1.0
            self.ctrl_head.bias[2 * H + 3] = -3.0   # sigmoid(-3.0) ≈ 0.047

        self.micro_fc1 = nn.Linear(N_PARAM_F_V2, H)
        self.micro_fc2 = nn.Linear(H, H)
        self.micro_out = nn.Linear(H, 1)
        nn.init.normal_(self.micro_out.weight, std=0.01)
        nn.init.zeros_(self.micro_out.bias)

        self.log_lr_2d = nn.Parameter(torch.tensor(math.log(self.cfg.init_lr_2d)))
        self.log_lr_low_rank = nn.Parameter(torch.tensor(math.log(self.cfg.init_lr_low_rank)))
        self.log_lr_1d = nn.Parameter(torch.tensor(math.log(self.cfg.init_lr_1d)))

    def forward_controllers(
        self,
        global_feat: torch.Tensor,
        tensor_feats: torch.Tensor,
        h_global: Optional[torch.Tensor] = None,
        h_tensors: Optional[torch.Tensor] = None,
    ) -> Tuple[dict, torch.Tensor, torch.Tensor]:
        N_t = tensor_feats.size(0)
        device = tensor_feats.device
        if h_global is None:
            h_global = torch.zeros(self.cfg.h_global, device=device, dtype=tensor_feats.dtype)
        if h_tensors is None:
            h_tensors = torch.zeros(N_t, self.cfg.d_tensor, device=device, dtype=tensor_feats.dtype)

        new_hg = self.global_gru(global_feat.unsqueeze(0), h_global.unsqueeze(0)).squeeze(0)
        hg_exp = new_hg.unsqueeze(0).expand(N_t, -1)
        x = self.tensor_in(torch.cat([hg_exp, tensor_feats], dim=-1))
        for blk in self.blocks:
            x = blk(x)
        new_ht = self.tensor_gru(x, h_tensors)
        head_in = torch.cat([self.out_ln(new_ht), tensor_feats, hg_exp], dim=-1)
        raw = self.ctrl_head(head_in)

        H = self.cfg.h_micro
        c_gate = torch.sigmoid(raw[:, 2 * H + 3]) if self.cfg.use_cautious else torch.zeros(N_t, device=device, dtype=raw.dtype)
        ctrl = {
            "gamma": 1.0 + 0.5 * torch.tanh(raw[:, :H]),
            "beta": 0.5 * torch.tanh(raw[:, H:2 * H]),
            # Bounded, well-conditioned modulation (prevents dual-head runaway eff_mult = gb * sm!)
            "g_base": 1.0 + 0.35 * torch.tanh(raw[:, 2 * H]),                                       # [0.65, 1.35], init 1.0
            "g_wd": torch.sigmoid(raw[:, 2 * H + 1] + self.cfg.wd_init_bias) * self.cfg.max_wd,     # [0, max_wd]
            "step_mult": torch.exp(torch.tanh(raw[:, 2 * H + 2] * 0.6) * 2.2),                      # [0.11, 9.0], smooth, init 1.0
            "c_gate": c_gate,
        }
        return ctrl, new_hg, new_ht

    def apply_micro_mlp(
        self,
        param_feat: torch.Tensor,
        g_raw: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        g_base: torch.Tensor,
        g_wd: torch.Tensor,
        step_mult: torch.Tensor,
        c_gate: torch.Tensor,
        is_matrix_2d: bool,
        base_dir: torch.Tensor,
        w_flat: torch.Tensor,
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
        if self.cfg.scale_corr and is_matrix_2d:
            base_rms = torch.sqrt((base_dir * base_dir).mean() + 1e-16).detach()
            direction = g_base * base_dir + 0.15 * base_rms * (corr - self.micro_out.bias.squeeze(0))
        elif self.cfg.scale_corr:
            direction = g_base * base_dir + 0.15 * corr
        else:
            direction = g_base * base_dir + 0.25 * corr
        if self.cfg.use_cautious:
            c_mask = torch.where(g_raw * direction > 0.0, torch.ones_like(direction), 1.0 - c_gate)
            direction = direction * c_mask
        step = -base_lr * shape_scale * step_mult * direction
        return step - g_wd * base_lr * w_flat


def save_nwl2_checkpoint(editor: NWL2Editor, path_safetensors: str, extra_meta: Optional[dict] = None):
    os.makedirs(os.path.dirname(path_safetensors) or ".", exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in editor.state_dict().items()}
    save_file(sd, path_safetensors)
    meta_path = path_safetensors.replace(".safetensors", ".json")
    meta = {"config": editor.cfg.to_dict(), "n_params": sum(p.numel() for p in editor.parameters())}
    if extra_meta:
        meta.update(extra_meta)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_nwl2_checkpoint(path_safetensors: str, device: torch.device) -> NWL2Editor:
    meta_path = path_safetensors.replace(".safetensors", ".json")
    cfg = NWL2Config()
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if "config" in meta:
            cfg = NWL2Config.from_dict(meta["config"])
    editor = NWL2Editor(cfg).to(device)
    editor.load_state_dict(load_file(path_safetensors, device=str(device)), strict=True)
    editor.eval()
    return editor


# ==============================================================================
# 3. FastLiveNWL2Optimizer (R6 Single-Launch Flat-Buffer Runtime)
# ==============================================================================

class FastLiveNWL2Optimizer:
    def __init__(
        self,
        model: nn.Module,
        editor: NWL2Editor,
        device: torch.device,
        b1: float = 0.9,
        b2: float = 0.99,
        ns_steps: int = 5,
        lr_mult: float = 1.0,
        total_steps: Optional[int] = None,
        use_triton: bool = True,
        quant_states: bool = True,
    ):
        self.model = model
        self.editor = editor
        self.cfg = editor.cfg
        self.device = device
        self.b1 = b1
        self.b2 = b2
        self.ns_steps = ns_steps
        self.lr_mult = float(lr_mult)
        self.meta = extract_tensor_meta_v4(model)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.loss_tracker = GlobalLossTrackerV2(total_steps=total_steps)
        self.h_global: Optional[torch.Tensor] = None
        self.h_tensors: Optional[torch.Tensor] = None
        self.global_step = 0
        self._has_prev_step = False

        all_fp32 = len(self.params) > 0 and all(p.dtype == torch.float32 and p.is_contiguous() for p in self.params)
        all_bf16 = len(self.params) > 0 and all(p.dtype == torch.bfloat16 and p.is_contiguous() for p in self.params)
        self._w_bf16 = all_bf16
        self.use_triton = use_triton and HAS_TRITON and (device.type == "cuda") and (all_fp32 or all_bf16)
        self.state_dtype = torch.float16 if (self.use_triton and quant_states) else torch.float32

        self._has_native_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
        self._amp_dtype = torch.bfloat16 if self._has_native_bf16 else torch.float16

        # Bake learned low-rank LR ratio into base scales
        lr_low_ratio = float(torch.exp(editor.log_lr_low_rank.detach() - editor.log_lr_2d.detach()).item())
        base_scales = []
        for m in self.meta:
            sc = m["aspect_scale"] if m["is_muon_eligible"] else 1.0
            if m["is_muon_eligible"] and m["is_low_rank"] > 0.5:
                sc *= lr_low_ratio
            base_scales.append(sc)
        self._base_scales_t = torch.tensor(base_scales, dtype=torch.float32, device=device)
        self.shape_scales_t = self._base_scales_t * self.lr_mult

        self.static_meta_t = _make_static_meta(self.meta, device, scale_invariant=self.cfg.scale_invariant_meta)

        n_t = len(self.params)
        self._p1_stats = torch.zeros(n_t, 6, dtype=torch.float32, device=device)
        self._p2_cos_stats = torch.zeros(n_t, 5, dtype=torch.float32, device=device)
        self._numels_t = torch.tensor([float(m["numel"]) for m in self.meta], dtype=torch.float32, device=device)
        self._prev_dw_rms_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._cos_prev_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._cos_ema_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._spec_cond_t = torch.zeros(n_t, dtype=torch.float32, device=device)
        self._last_g_dw_sq = torch.zeros((), dtype=torch.float32, device=device)
        self._inv_u_all = torch.ones(n_t, dtype=torch.float32, device=device)

        bmm_map = defaultdict(list)
        for tid, (m, p) in enumerate(zip(self.meta, self.params)):
            if m["is_muon_eligible"]:
                r = p.shape[0]
                c = int(p.numel() // r)
                bmm_map[(r, c)].append(tid)
        self._bmm_groups = list(bmm_map.values())

        self._bmm_g_bufs, self._bmm_u_bufs, self._bmm_v_bufs = [], [], []
        self._bmm_tids_t, self._bmm_has_v = [], []
        bmm_g_ptrs = [0] * n_t
        bmm_u_ptrs = [0] * n_t
        self._steps = [0] * n_t
        self._flat_offsets = []
        _off = 0
        for p in self.params:
            _n = p.numel()
            self._flat_offsets.append((_off, _n))
            _off += _n

        if self.use_triton:
            self._p2_blk = R6_P2_BLOCK
            self._p1_blk = int(_r6.R6_P1_BLOCK)
            self._p1_warps = int(_r6.R6_P1_WARPS)
            self._u_in_g = bool(_r6.R6_U_IN_G)
            self._row_scale = self._u_in_g and bool(getattr(_r6, "R6_ROW_SCALE_P2", False))
            self._bmm_rs_bufs = []
            rs_ptrs = [0] * n_t
            rs_ncols = [1] * n_t
            self._b1_tid, self._b1_loc, self._b1_flt, self._t_numels, tot_el = build_flat_block_map(self.params, self._p1_blk, device)
            self._b2_tid, self._b2_loc, self._b2_flt, _, _ = build_flat_block_map(self.params, self._p2_blk, device)
            # R6-opt: persistent per-step scalars. One device vector [bc1 | bc2 | bcv | global feats]
            # filled by ONE non_blocking H2D copy from a 2-slot pinned ring (event-guarded reuse).
            n_f = 3 * n_t + N_GLOBAL_F_V2
            self._stg_fd = torch.ones(n_f, dtype=torch.float32, device=device)
            self._bc_d = self._stg_fd[: 3 * n_t].view(3, n_t)
            self._gfeat_d = self._stg_fd[3 * n_t:]
            self._stg_f = [torch.ones(n_f, dtype=torch.float32, pin_memory=True) for _ in range(2)]
            self._stg_p = [torch.zeros(n_t, dtype=torch.int64, pin_memory=True) for _ in range(2)]
            self._stg_ev = [None, None]
            self._stg_i = 0
            self._g_ptrs_d = torch.zeros(n_t, dtype=torch.int64, device=device)
            self._last_g_ptr_list = None
            self._g_keep = [[], []]
            # Static controller state + CUDA-graph bookkeeping
            self._hg_s = torch.zeros(self.cfg.h_global, dtype=torch.float32, device=device)
            self._ht_s = torch.zeros(n_t, self.cfg.d_tensor, dtype=torch.float32, device=device)
            self._graph = None
            self._graph_key = None
            self._graph_pending_key = None
            self._graph_stable = 0
            self._graph_captures = 0
            self._graph_failed = False
            self._pe_side_streams = []
            self._w_ptrs = torch.tensor([p.data_ptr() for p in self.params], dtype=torch.int64, device=device)
            self._flat_m1 = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_m2 = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_v = torch.zeros(tot_el, dtype=torch.float32, device=device)
            self._flat_pdw = torch.zeros(tot_el, dtype=self.state_dtype, device=device)
            self._flat_dema = torch.zeros(tot_el, dtype=self.state_dtype, device=device)

            for grp in self._bmm_groups:
                p0 = self.params[grp[0]]
                r = p0.shape[0]
                c = int(p0.numel() // r)
                B_g = len(grp)
                gb = torch.zeros((B_g, r, c), dtype=self._amp_dtype, device=device)
                # R6-opt: U is written back into the G staging buffer (G is dead after Polar Express)
                ub = gb if self._u_in_g else torch.zeros((B_g, r, c), dtype=self._amp_dtype, device=device)
                vb = torch.zeros((B_g, r, 1), dtype=torch.float32, device=device)
                self._bmm_g_bufs.append(gb)
                self._bmm_u_bufs.append(ub)
                self._bmm_v_bufs.append(vb)
                self._bmm_tids_t.append(torch.tensor(grp, dtype=torch.long, device=device))
                self._bmm_has_v.append(False)
                rb = torch.zeros((B_g, r), dtype=torch.float32, device=device) if self._row_scale else None
                self._bmm_rs_bufs.append(rb)
                for k, tid in enumerate(grp):
                    bmm_g_ptrs[tid] = gb[k].data_ptr()
                    bmm_u_ptrs[tid] = ub[k].data_ptr()
                    if rb is not None:
                        rs_ptrs[tid] = rb[k].data_ptr()
                        rs_ncols[tid] = c
            self._bmm_g_ptrs = torch.tensor(bmm_g_ptrs, dtype=torch.int64, device=device)
            self._bmm_u_ptrs = torch.tensor(bmm_u_ptrs, dtype=torch.int64, device=device)
            self._rs_ptrs = torch.tensor(rs_ptrs, dtype=torch.int64, device=device) if self._row_scale else None
            self._rs_ncols = torch.tensor(rs_ncols, dtype=torch.int32, device=device) if self._row_scale else None
            # Polar-Express issue order (largest first) for multi-stream round-robin balance
            def _pe_cost(grp):
                p0 = self.params[grp[0]]
                r = p0.shape[0]
                c = int(p0.numel() // r)
                return len(grp) * r * c * min(r, c)
            self._pe_order = sorted(range(len(self._bmm_groups)), key=lambda gi: -_pe_cost(self._bmm_groups[gi]))
            self._states = None
        else:
            self._states = [
                {
                    "m1": torch.zeros_like(p, dtype=torch.float32),
                    "m2": torch.zeros_like(p, dtype=torch.float32),
                    "v": torch.zeros_like(p, dtype=torch.float32),
                    "rv": None,
                    "pdw": None,
                    "dema": None,
                }
                for p in self.params
            ]

    @torch.no_grad()
    def set_lr_mult(self, lr_mult: float):
        self.lr_mult = float(lr_mult)
        self.shape_scales_t.copy_(self._base_scales_t).mul_(self.lr_mult)

    @torch.no_grad()
    def step(self, loss_val: float):
        self.global_step += 1
        if self.use_triton:
            self._step_triton_r6(loss_val)
        else:
            self._step_pytorch(loss_val)

    # Index of `log_dw_w` (global ||dW|| / ||W||) in GlobalLossTrackerV2's feature vector
    _R6_LOG_DW_W_FEAT = 11

    def _step_triton_r6(self, loss_val: float):
        n_t = len(self.params)
        g_keep, g_ptr_list = [], []
        steps = self._steps
        f32 = torch.float32
        for tid, p in enumerate(self.params):
            gc = p.grad
            if gc is None:
                g_ptr_list.append(0)
                continue
            steps[tid] += 1
            if gc.dtype != f32 or not gc.is_contiguous():
                gc = gc.detach().float().contiguous()
                g_keep.append(gc)
            g_ptr_list.append(gc.data_ptr())
        # Bias corrections, vectorised (float64 pow like the scalar Python code; 1.0 where grad is None)
        has_g = np.asarray(g_ptr_list, dtype=np.int64) != 0
        t_np = np.maximum(np.asarray(steps, dtype=np.float64), 1.0)
        bc1_l = np.where(has_g, 1.0 / (1.0 - np.power(self.b1, t_np)), 1.0)
        bc2_l = np.where(has_g, 1.0 / (1.0 - np.power(0.95, t_np)), 1.0)
        bcv_l = np.where(has_g, 1.0 / (1.0 - np.power(self.b2, t_np)), 1.0)
        no_sync = bool(_r6.R6_NO_SYNC)

        # R6-opt: 2-slot pinned staging ring -> ONE non_blocking H2D copy of [bc1 | bc2 | bcv | g_feat].
        # A slot (and its converted FP32 grads in _g_keep[slot]) is only rewritten after the event
        # recorded at the END of that slot's previous step has completed on the GPU.
        slot = self._stg_i
        self._stg_i ^= 1
        if self._stg_ev[slot] is not None:
            self._stg_ev[slot].synchronize()
        self._g_keep[slot] = g_keep
        fh = self._stg_f[slot]
        fnp = fh.numpy()
        fnp[0:n_t] = bc1_l
        fnp[n_t:2 * n_t] = bc2_l
        fnp[2 * n_t:3 * n_t] = bcv_l
        if no_sync:
            # The tracker needs ||dW|| and ||W|| only for feature `log_dw_w`; that feature is recomputed
            # on the GPU inside the step with the same formula, so the step needs no host sync at all.
            gf = self.loss_tracker.update_and_get_features(loss_val, 1.0, 1.0, torch.device("cpu"))
            fnp[3 * n_t:] = gf.numpy()
        self._stg_fd.copy_(fh, non_blocking=True)
        if g_ptr_list != self._last_g_ptr_list:
            ph = self._stg_p[slot]
            ph.numpy()[:] = g_ptr_list
            self._g_ptrs_d.copy_(ph, non_blocking=True)
            self._last_g_ptr_list = g_ptr_list

        # Static recurrent controller state (graph-safe); external assignments (load_state_dict) are copied in
        if self.h_global is not self._hg_s:
            if self.h_global is None:
                self._hg_s.zero_()
            else:
                self._hg_s.copy_(self.h_global)
        if self.h_tensors is not self._ht_s:
            if self.h_tensors is None:
                self._ht_s.zero_()
            else:
                self._ht_s.copy_(self.h_tensors)

        missing = {}
        if not has_g.all():
            for g_idx, grp in enumerate(self._bmm_groups):
                mk = [k for k, tid in enumerate(grp) if g_ptr_list[tid] == 0]
                if mk:
                    missing[g_idx] = mk
        has_prev = self._has_prev_step
        if _r6.R6_P2_IMPL in ("cw", "cwfast", "cwh"):
            _r6._r6_micro_weight_args(*self._r6_micro_tensors())   # (re)fill the scalar cache OUTSIDE any capture

        ran = False
        use_graph = (no_sync and bool(_r6.R6_CUDA_GRAPH) and not self._graph_failed and has_prev
                     and not missing and all(self._bmm_has_v))
        if use_graph:
            key = self._r6_graph_key()
            if self._graph is not None and key == self._graph_key:
                self._graph.replay()
                ran = True
            else:
                self._graph = None
                if key == self._graph_pending_key:
                    self._graph_stable += 1
                else:
                    self._graph_pending_key, self._graph_stable = key, 1
                # capture only after one eager step with this exact configuration (all kernels compiled)
                if self._graph_stable >= 2 and self._graph_captures < int(_r6.R6_GRAPH_MAX_CAPTURES):
                    ran = self._r6_capture_and_replay(key, has_prev)
        if not ran:
            self._r6_body(has_prev, missing, no_sync, loss_val)
        if self._stg_ev[slot] is None:
            self._stg_ev[slot] = torch.cuda.Event()
        self._stg_ev[slot].record()
        self._has_prev_step = True
        self.h_global, self.h_tensors = self._hg_s, self._ht_s

    def _r6_micro_tensors(self):
        return (
            self.editor.micro_fc1.weight.detach().contiguous(),
            self.editor.micro_fc1.bias.detach().contiguous(),
            self.editor.micro_fc2.weight.detach().contiguous(),
            self.editor.micro_fc2.bias.detach().contiguous(),
            self.editor.micro_out.weight.detach().reshape(-1).contiguous(),
            self.editor.micro_out.bias.detach().reshape(-1).contiguous(),
        )

    def _r6_graph_key(self):
        m_key = (
            tuple((t.data_ptr(), t._version, tuple(t.shape)) for t in self._r6_micro_tensors())
            if _r6.R6_P2_IMPL in ("cw", "cwfast", "cwh") else None
        )
        return (
            m_key,          # Micro-MLP weights are baked into the graph
            tuple(p.data_ptr() for p in self.editor.parameters()),
            self.ns_steps, int(_r6.R6_PE_STREAMS), _r6.R6_P2_IMPL, _r6.R6_P2_WARPS,
            self.cfg.use_cautious, self.cfg.scale_corr, self.cfg.use_spectral_cond, self.editor.training,
            bool(getattr(_r6, "R6_COMPILE_CTRL", False)),
        )

    def _r6_capture_and_replay(self, key, has_prev) -> bool:
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                self._r6_body(has_prev, {}, True, 0.0)
        except Exception as e:  # pragma: no cover - depends on driver / torch build
            import warnings
            self._graph_failed = True
            warnings.warn(f"R6: CUDA graph capture failed, using eager steps: {e!r}")
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            return False
        self._graph, self._graph_key = g, key
        self._graph_captures += 1
        g.replay()
        return True

    def _r6_pe_group(self, g_idx: int, mk):
        tids = self._bmm_tids_t[g_idx]
        V = self._bmm_v_bufs[g_idx]
        saved_v = [(k, V[k].clone()) for k in mk] if (mk and self._bmm_has_v[g_idx]) else None
        saved_sc = None
        if mk and self._u_in_g:
            # G now holds last step's U for grad-less members (not its stale g_nes): keep their
            # spec_cond / inv_u exactly as the stale-g_nes recomputation would (= unchanged values).
            mk_t = tids[torch.tensor(mk, dtype=torch.long, device=tids.device)]
            saved_sc = (mk_t, self._spec_cond_t[mk_t].clone(), self._inv_u_all[mk_t].clone())
        inv_u_b, cond_b = batched_normuon_group_inplace_r6(
            self._bmm_g_bufs[g_idx], V, self._bmm_u_bufs[g_idx],
            beta2=0.95, steps=self.ns_steps, has_row_v=self._bmm_has_v[g_idx], inplace_g=self._u_in_g,
            row_scale_out=self._bmm_rs_bufs[g_idx] if self._row_scale else None,
            scatter_out=((tids, self._inv_u_all, self._spec_cond_t if self.cfg.use_spectral_cond else None)
                         if self._row_scale else None),
        )
        if saved_v is not None:
            for k, vk in saved_v:
                V[k].copy_(vk)
        self._bmm_has_v[g_idx] = True
        if inv_u_b is not None:
            self._inv_u_all.index_copy_(0, tids, inv_u_b)
            if self.cfg.use_spectral_cond:
                self._spec_cond_t.index_copy_(0, tids, cond_b)
        if saved_sc is not None:
            mk_t, sc, iu = saved_sc
            self._spec_cond_t.index_copy_(0, mk_t, sc)
            self._inv_u_all.index_copy_(0, mk_t, iu)

    def _r6_body(self, has_prev: bool, missing: dict, no_sync: bool, loss_val: float):
        """Device-side work of one R6 step. With `no_sync=True` it performs no host synchronisation
        and only touches persistent buffers, so it can be captured into a CUDA graph."""
        self._p1_stats.zero_()
        inv_bc1_t, inv_bc2_t, inv_bcv_t = self._bc_d[0], self._bc_d[1], self._bc_d[2]
        g_ptrs = self._g_ptrs_d

        # Pass 1: 1 global launch (moments + stats + cautious_count + g_nes pack!)
        triton_r6_flat_pass1(
            self._b1_tid, self._b1_loc, self._b1_flt, self._t_numels,
            self._w_ptrs, g_ptrs, self._bmm_g_ptrs,
            self._flat_m1, self._flat_m2, self._flat_v,
            self._p1_stats, inv_bc1_t, inv_bc2_t,
            self.b1, self.b2, u_fp16=(self._amp_dtype == torch.float16), w_bf16=self._w_bf16,
            block_size=self._p1_blk, num_warps=self._p1_warps,
        )

        g_w_sq = self._p1_stats[:, 0].sum()
        if no_sync:
            # == GlobalLossTrackerV2's log_dw_w: clamp(log10(||dW_prev|| / (||W|| + 1e-8) + 1e-8) / 4, -3, 2)
            g_dw = self._last_g_dw_sq.sqrt()
            ldw = torch.clamp(torch.log10(g_dw / (g_w_sq.sqrt() + 1e-8) + 1e-8) / 4.0, -3.0, 2.0)
            self._gfeat_d[self._R6_LOG_DW_W_FEAT:self._R6_LOG_DW_W_FEAT + 1].copy_(ldw.reshape(1))
            g_feat = self._gfeat_d
        else:
            g_norms = torch.stack([g_w_sq.sqrt(), self._last_g_dw_sq.sqrt()]).tolist()
            g_feat = self.loss_tracker.update_and_get_features(loss_val, g_norms[1], g_norms[0], self.device)

        # Pass 1.5: zero-stack in-place NorMuon + free spectral_cond (optionally multi-stream)
        nst = max(1, int(_r6.R6_PE_STREAMS))
        if nst > 1 and len(self._bmm_groups) > 1:
            main = torch.cuda.current_stream(self.device)
            while len(self._pe_side_streams) < nst - 1:
                self._pe_side_streams.append(torch.cuda.Stream(self.device))
            side = self._pe_side_streams[: nst - 1]
            for s in side:
                s.wait_stream(main)
            streams = [main] + side
            for rank, g_idx in enumerate(self._pe_order):
                with torch.cuda.stream(streams[rank % nst]):
                    self._r6_pe_group(g_idx, missing.get(g_idx))
            for s in side:
                main.wait_stream(s)
        else:
            for g_idx in range(len(self._bmm_groups)):
                self._r6_pe_group(g_idx, missing.get(g_idx))

        if getattr(_r6, "R6_COMPILE_CTRL", False):
            if getattr(self, "_ctrl_compiled", None) is None:
                self._ctrl_compiled = torch.compile(self._r6_ctrl_block, dynamic=False)
            ctrl_fn = self._ctrl_compiled
        else:
            ctrl_fn = self._r6_ctrl_block
        ctrl, new_hg, new_ht, w_rms_all, inv_g_all, lr_2d, lr_1d = ctrl_fn(g_feat, self._hg_s, self._ht_s)
        self._hg_s.copy_(new_hg)
        self._ht_s.copy_(new_ht)
        fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b = self._r6_micro_tensors()
        self._r6_pass2_and_post(has_prev, ctrl, w_rms_all, inv_g_all, lr_2d, lr_1d,
                                fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b, inv_bc1_t, inv_bc2_t, inv_bcv_t, g_ptrs)

    def _r6_ctrl_block(self, g_feat, hg, ht):
        """Dynamic features + batched controller (pure tensor function: optionally torch.compile'd)."""
        w_rms_all = torch.sqrt(self._p1_stats[:, 0] / self._numels_t + 1e-16)
        g_rms_all = torch.sqrt(self._p1_stats[:, 1] / self._numels_t + 1e-16)
        m1_rms_all = torch.sqrt(self._p1_stats[:, 2] / self._numels_t + 1e-16)
        inv_g_all = 1.0 / torch.clamp_min(g_rms_all, 1e-8)
        g_max_all = self._p1_stats[:, 3]
        gz_all = self._p1_stats[:, 4] / self._numels_t
        c_frac_all = (self._p1_stats[:, 5] / self._numels_t) if self.cfg.use_cautious else torch.zeros_like(gz_all)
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
            c_frac_all,
            self._spec_cond_t if self.cfg.use_spectral_cond else torch.zeros_like(gz_all),
        ], dim=-1)

        t_feats = torch.cat([dyn_mat, self.static_meta_t], dim=-1)
        ctrl, new_hg, new_ht = self.editor.forward_controllers(g_feat, t_feats, hg, ht)
        ctrl = {k: v.contiguous() for k, v in ctrl.items()}
        lr_2d = torch.exp(self.editor.log_lr_2d)
        lr_1d = torch.exp(self.editor.log_lr_1d)
        return ctrl, new_hg, new_ht, w_rms_all, inv_g_all, lr_2d, lr_1d

    def _r6_pass2_and_post(self, has_prev, ctrl, w_rms_all, inv_g_all, lr_2d, lr_1d,
                           fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b, inv_bc1_t, inv_bc2_t, inv_bcv_t, g_ptrs):
        # Pass 2: 1 global launch (Micro-MLP + soft Cautious gate + W update + cosines!)
        self._p2_cos_stats.zero_()
        triton_r6_flat_pass2(
            self._b2_tid, self._b2_loc, self._b2_flt, self._t_numels,
            self._w_ptrs, g_ptrs, self._bmm_u_ptrs,
            self._flat_m1, self._flat_m2, self._flat_v,
            self._flat_pdw, self._flat_dema, self._p2_cos_stats,
            fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
            ctrl["gamma"].contiguous(), ctrl["beta"].contiguous(),
            ctrl["g_base"].contiguous(), ctrl["g_wd"].contiguous(),
            ctrl["step_mult"].contiguous(), ctrl["c_gate"].contiguous(),
            lr_2d, lr_1d, self.shape_scales_t,
            inv_g_all, w_rms_all, self._inv_u_all,
            inv_bc1_t, inv_bc2_t, inv_bcv_t,
            has_prev=has_prev, u_fp16=(self._amp_dtype == torch.float16),
            w_bf16=self._w_bf16, use_cautious=self.cfg.use_cautious,
            scale_corr=self.cfg.scale_corr, block_size=self._p2_blk,
            row_scale_ptrs=self._rs_ptrs if self._row_scale else None,
            row_ncols=self._rs_ncols if self._row_scale else None,
        )

        # Post-stats, in place (persistent buffers -> graph-safe)
        dw_sq = self._p2_cos_stats[:, 0]
        torch.sqrt(dw_sq / self._numels_t + 1e-16, out=self._prev_dw_rms_t)
        self._last_g_dw_sq.copy_(dw_sq.sum())
        if has_prev:
            self._cos_prev_t.copy_(self._p2_cos_stats[:, 1] / torch.sqrt(dw_sq * self._p2_cos_stats[:, 2] + 1e-16))
            self._cos_ema_t.copy_(self._p2_cos_stats[:, 3] / torch.sqrt(dw_sq * self._p2_cos_stats[:, 4] + 1e-16))

    def _step_pytorch(self, loss_val: float):
        # Portable CPU / non-uniform dtype fallback matching R6 math exactly
        dyn_rows = []
        prep = []
        g_w_sq = 0.0
        g_dw_sq = 0.0
        for tid, (m, p, st) in enumerate(zip(self.meta, self.params, self._states)):
            if p.grad is None:
                prep.append(None)
                dyn_rows.append(torch.zeros(10, device=self.device))
                continue
            self._steps[tid] += 1
            t = self._steps[tid]
            gd = p.grad.detach().float()
            wf = p.detach().float().reshape(-1)
            gf = gd.reshape(-1)
            st["m1"].mul_(self.b1).add_(gd, alpha=1.0 - self.b1)
            st["m2"].mul_(0.95).add_(gd, alpha=0.05)
            st["v"].mul_(self.b2).addcmul_(gd, gd, value=1.0 - self.b2)
            m1_bc = st["m1"] / (1.0 - self.b1 ** t)
            m2_bc = st["m2"] / (1.0 - 0.95 ** t)
            rms_v = torch.sqrt(st["v"] / (1.0 - self.b2 ** t) + 1e-12)
            m1f, m2f, rmsf = m1_bc.reshape(-1), m2_bc.reshape(-1), rms_v.reshape(-1)
            g_rms = torch.sqrt((gf * gf).mean() + 1e-16)
            w_rms = torch.sqrt((wf * wf).mean() + 1e-16)
            m1_rms = torch.sqrt((m1f * m1f).mean() + 1e-16)
            inv_g = 1.0 / torch.clamp_min(g_rms, 1e-8)
            gz = (gf.abs() <= 1e-12).float().mean()
            cf = (gf * st["m1"].reshape(-1) > 0).float().mean() if self.cfg.use_cautious else torch.zeros((), device=self.device)
            snr = torch.clamp(m1_rms * inv_g, 0.0, 5.0) / 5.0
            g_w_sq += float((wf * wf).sum().item())

            if st["pdw"] is not None:
                pdw = st["pdw"]
                g_dw_sq += float((pdw * pdw).sum().item())
                pdw_rms = torch.sqrt((pdw * pdw).mean() + 1e-16)
                cos_p = self._cos_prev_t[tid]
                cos_e = self._cos_ema_t[tid]
            else:
                pdw_rms = torch.zeros((), device=self.device)
                cos_p = torch.zeros((), device=self.device)
                cos_e = torch.zeros((), device=self.device)

            adam_dir = (m1f / (rmsf + 1e-6)).clamp(-5.0, 5.0)
            s_cond = torch.zeros((), device=self.device)
            if m["is_muon_eligible"]:
                g_nes = gd + m2_bc * 0.95
                g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
                u_n, n_rv = normuon_direction(g_2d, st["rv"], beta2=0.95, steps=self.ns_steps)
                st["rv"] = n_rv
                u_flat = u_n.reshape(-1).float()
                u_rms = torch.sqrt((u_flat * u_flat).mean() + 1e-16)
                u_feat = (u_flat / torch.clamp_min(u_rms, 1e-6)).clamp(-5.0, 5.0)
                base_dir = u_flat
                if self.cfg.use_spectral_cond:
                    # Exact step-0 Gram ratio matching R6
                    x0 = g_2d.float()
                    if x0.size(0) > x0.size(1):
                        x0 = x0.t()
                    x0 = x0 / (x0.norm() * 1.01 + 1e-6)
                    A0 = x0 @ x0.t()
                    s_cond = (A0.norm() / A0.diagonal().sum().clamp_min(1e-6)).clamp(0.0, 1.0)
            else:
                u_feat = adam_dir
                base_dir = adam_dir

            dyn_rows.append(torch.stack([
                torch.clamp(torch.log10(w_rms + 1e-8) / 3.0, -3.0, 2.0),
                torch.clamp(torch.log10(g_rms + 1e-8) / 4.0, -3.0, 2.0),
                torch.clamp(torch.log10(pdw_rms / (w_rms + 1e-8) + 1e-8) / 4.0, -3.0, 2.0),
                cos_p, cos_e,
                torch.clamp(torch.log1p(gf.abs().max() * inv_g) / 3.0, 0.0, 3.0),
                gz, snr, cf, s_cond,
            ]))
            pf = torch.stack([
                torch.asinh(gf * inv_g), torch.asinh(m1f * inv_g), torch.asinh(m2f * inv_g),
                (torch.log10(rmsf * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0),
                adam_dir, (wf / (w_rms + 1e-6)).clamp(-5.0, 5.0),
                torch.tanh(gf * inv_g * 5.0), u_feat,
            ], dim=-1)
            prep.append((pf, gf, base_dir, wf, m["is_muon_eligible"], m["is_low_rank"] > 0.5))

        g_feat = self.loss_tracker.update_and_get_features(loss_val, math.sqrt(g_dw_sq), math.sqrt(g_w_sq), self.device)
        t_feats = torch.cat([torch.stack(dyn_rows, dim=0), self.static_meta_t], dim=-1)
        ctrl, self.h_global, self.h_tensors = self.editor.forward_controllers(g_feat, t_feats, self.h_global, self.h_tensors)

        for tid, (m, p, st, pr) in enumerate(zip(self.meta, self.params, self._states, prep)):
            if pr is None:
                continue
            pf, gf, base_dir, wf, is_2d, is_lr = pr
            sc = m["aspect_scale"] if is_2d else 1.0
            dw = self.editor.apply_micro_mlp(
                pf, gf, ctrl["gamma"][tid], ctrl["beta"][tid],
                ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid], ctrl["c_gate"][tid],
                is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf,
                shape_scale=sc * self.lr_mult, is_low_rank=is_lr,
            )
            dw = torch.nan_to_num(dw, 0.0).clamp(-1e4, 1e4)
            p.add_(dw.view_as(p).to(p.dtype))
            if st["pdw"] is not None:
                self._cos_prev_t[tid] = F.cosine_similarity(dw.unsqueeze(0), st["pdw"].unsqueeze(0), dim=1).squeeze(0)
                self._cos_ema_t[tid] = F.cosine_similarity(dw.unsqueeze(0), st["dema"].unsqueeze(0), dim=1).squeeze(0)
                st["dema"] = 0.85 * st["dema"] + 0.15 * dw
            else:
                st["dema"] = dw.clone()
            st["pdw"] = dw.clone()

    def state_dict(self) -> dict:
        sd = {
            "global_step": self.global_step,
            "lr_mult": self.lr_mult,
            "has_prev_step": self._has_prev_step,
            "tracker": self.loss_tracker.to_dict(),
            "h_global": None if self.h_global is None else self.h_global.detach().clone().cpu(),
            "h_tensors": None if self.h_tensors is None else self.h_tensors.detach().clone().cpu(),
            "prev_dw_rms_t": self._prev_dw_rms_t.detach().clone().cpu(),
            "cos_prev_t": self._cos_prev_t.detach().clone().cpu(),
            "cos_ema_t": self._cos_ema_t.detach().clone().cpu(),
            "spec_cond_t": self._spec_cond_t.detach().clone().cpu(),
            "last_g_dw_sq": self._last_g_dw_sq.detach().clone().cpu(),
            "steps": list(self._steps),
        }
        if self.use_triton:
            sd["flat"] = {
                "m1": self._flat_m1.detach().clone().cpu(),
                "m2": self._flat_m2.detach().clone().cpu(),
                "v": self._flat_v.detach().clone().cpu(),
                "pdw": self._flat_pdw.detach().clone().cpu(),
                "dema": self._flat_dema.detach().clone().cpu(),
                "bmm_v": [vb.detach().clone().cpu() for vb in self._bmm_v_bufs],
                "bmm_has_v": list(self._bmm_has_v),
            }
        else:
            sd["per_tensor"] = [
                {k: (None if st[k] is None else st[k].detach().clone().cpu()) for k in ("m1", "m2", "v", "rv", "pdw", "dema")}
                for st in self._states
            ]
        return sd

    @torch.no_grad()
    def load_state_dict(self, sd: dict):
        self.global_step = int(sd["global_step"])
        self.set_lr_mult(float(sd["lr_mult"]))
        self._has_prev_step = bool(sd["has_prev_step"])
        self.loss_tracker.load_dict(sd["tracker"])
        self.h_global = None if sd["h_global"] is None else sd["h_global"].to(self.device)
        self.h_tensors = None if sd["h_tensors"] is None else sd["h_tensors"].to(self.device)
        self._prev_dw_rms_t.copy_(sd["prev_dw_rms_t"].to(self.device))
        self._cos_prev_t.copy_(sd["cos_prev_t"].to(self.device))
        self._cos_ema_t.copy_(sd["cos_ema_t"].to(self.device))
        self._spec_cond_t.copy_(sd["spec_cond_t"].to(self.device))
        self._last_g_dw_sq.copy_(sd["last_g_dw_sq"].to(self.device))
        self._steps = [int(x) for x in sd["steps"]]
        if self.use_triton:
            # Invalidate any captured CUDA graph & cached grad pointers before mutating state
            self._graph = None
            self._graph_key = None
            self._graph_pending_key = None
            self._graph_stable = 0
            self._last_g_ptr_list = None
            if "flat" in sd:
                fl = sd["flat"]
                self._flat_m1.copy_(fl["m1"].to(self.device, dtype=self.state_dtype))
                self._flat_m2.copy_(fl["m2"].to(self.device, dtype=self.state_dtype))
                self._flat_v.copy_(fl["v"].to(self.device))
                self._flat_pdw.copy_(fl["pdw"].to(self.device, dtype=self.state_dtype))
                self._flat_dema.copy_(fl["dema"].to(self.device, dtype=self.state_dtype))
                for vb, svb in zip(self._bmm_v_bufs, fl["bmm_v"]):
                    vb.copy_(svb.to(self.device))
                self._bmm_has_v = list(fl["bmm_has_v"])
            elif "per_tensor" in sd:
                # Portable CPU/PyTorch -> GPU/Triton state conversion
                pts = sd["per_tensor"]
                for tid, ((off, num), src) in enumerate(zip(self._flat_offsets, pts)):
                    self._flat_m1[off:off + num].copy_(src["m1"].reshape(-1).to(self.device, dtype=self.state_dtype))
                    self._flat_m2[off:off + num].copy_(src["m2"].reshape(-1).to(self.device, dtype=self.state_dtype))
                    self._flat_v[off:off + num].copy_(src["v"].reshape(-1).to(self.device, dtype=torch.float32))
                    if src["pdw"] is not None:
                        self._flat_pdw[off:off + num].copy_(src["pdw"].reshape(-1).to(self.device, dtype=self.state_dtype))
                    else:
                        self._flat_pdw[off:off + num].zero_()
                    if src["dema"] is not None:
                        self._flat_dema[off:off + num].copy_(src["dema"].reshape(-1).to(self.device, dtype=self.state_dtype))
                    else:
                        self._flat_dema[off:off + num].zero_()
                for g_idx, grp in enumerate(self._bmm_groups):
                    any_rv = False
                    for k, tid in enumerate(grp):
                        rv = pts[tid].get("rv")
                        if rv is not None:
                            self._bmm_v_bufs[g_idx][k].copy_(rv.to(self.device, dtype=torch.float32))
                            any_rv = True
                        else:
                            self._bmm_v_bufs[g_idx][k].zero_()
                    self._bmm_has_v[g_idx] = any_rv
        elif self._states is not None:
            if "per_tensor" in sd:
                for st, src in zip(self._states, sd["per_tensor"]):
                    for k, v in src.items():
                        st[k] = None if v is None else v.to(self.device)
            elif "flat" in sd:
                # Portable GPU/Triton -> CPU/PyTorch state conversion
                fl = sd["flat"]
                m1_f = fl["m1"].to(self.device, dtype=torch.float32)
                m2_f = fl["m2"].to(self.device, dtype=torch.float32)
                v_f = fl["v"].to(self.device, dtype=torch.float32)
                pdw_f = fl["pdw"].to(self.device, dtype=torch.float32)
                dema_f = fl["dema"].to(self.device, dtype=torch.float32)
                for tid, ((off, num), p, st) in enumerate(zip(self._flat_offsets, self.params, self._states)):
                    st["m1"] = m1_f[off:off + num].reshape_as(p).clone()
                    st["m2"] = m2_f[off:off + num].reshape_as(p).clone()
                    st["v"] = v_f[off:off + num].reshape_as(p).clone()
                    st["pdw"] = pdw_f[off:off + num].clone() if self._has_prev_step else None
                    st["dema"] = dema_f[off:off + num].clone() if self._has_prev_step else None
                    st["rv"] = None
                for g_idx, grp in enumerate(self._bmm_groups):
                    if g_idx < len(fl["bmm_has_v"]) and fl["bmm_has_v"][g_idx]:
                        vb = fl["bmm_v"][g_idx].to(self.device, dtype=torch.float32)
                        for k, tid in enumerate(grp):
                            self._states[tid]["rv"] = vb[k].clone()


class _ParamContainer(nn.Module):
    def __init__(self, params: Iterable[torch.Tensor]):
        super().__init__()
        self.params = nn.ParameterList([p for p in params if p.requires_grad])


class NWL2(torch.optim.Optimizer):
    """Drop-in PyTorch `torch.optim.Optimizer` backed by NWL-2 + R6 Triton kernel."""
    def __init__(
        self,
        model_or_params: Union[nn.Module, Iterable[torch.Tensor]],
        editor: Optional[NWL2Editor] = None,
        checkpoint_path: Optional[str] = None,
        lr_mult: float = 1.0,
        total_steps: Optional[int] = None,
        ns_steps: int = 5,
        quant_states: bool = True,
        use_triton: bool = True,
    ):
        if isinstance(model_or_params, nn.Module):
            model = model_or_params
            params = [p for p in model.parameters() if p.requires_grad]
        else:
            warnings.warn(
                "NWL2 received a parameter iterable instead of an `nn.Module`. Parameter names are lost, "
                "so embeddings/lm_head/routers/norms cannot be excluded from Polar-Express NorMuon by name. "
                "Pass the `nn.Module` directly (e.g. `NWL2(model, ...)`) to preserve layer classification.",
                UserWarning,
                stacklevel=2,
            )
            params = [p for p in model_or_params if p.requires_grad]
            model = _ParamContainer(params)
        if not params:
            raise ValueError("NWL2 received empty parameter list.")
        device = params[0].device
        super().__init__(params, dict(lr=lr_mult, total_steps=total_steps))
        if editor is None:
            if checkpoint_path is None:
                raise ValueError("Provide either `editor` or `checkpoint_path`.")
            editor = load_nwl2_checkpoint(checkpoint_path, device)
        self._editor = editor
        self._last_loss = 1.0
        self._pending_loss: Optional[float] = None
        self._missing_loss_steps = 0
        self._warned_missing_loss = False
        self._engine = FastLiveNWL2Optimizer(
            model, editor, device, ns_steps=ns_steps, lr_mult=lr_mult,
            total_steps=total_steps, use_triton=use_triton, quant_states=quant_states,
        )

    def set_loss(self, loss: Union[float, torch.Tensor]):
        """Set current step loss before calling `GradScaler.step(opt)` (which invokes `opt.step()` with no args)."""
        self._pending_loss = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None, loss: Optional[Union[float, torch.Tensor]] = None):
        ret = None
        if closure is not None:
            with torch.enable_grad():
                ret = closure()
            loss_val = float(ret.detach().item())
            self._pending_loss = None
            self._missing_loss_steps = 0
        elif loss is not None:
            loss_val = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
            self._pending_loss = None
            self._missing_loss_steps = 0
        elif self._pending_loss is not None:
            loss_val = self._pending_loss
            self._pending_loss = None
            self._missing_loss_steps = 0
        else:
            loss_val = self._last_loss
            self._missing_loss_steps += 1
            if self._missing_loss_steps >= 2 and not self._warned_missing_loss:
                self._warned_missing_loss = True
                warnings.warn(
                    "NWL2.step() was called repeatedly without `loss`, `closure`, or `opt.set_loss(loss)`. "
                    "GlobalLossTrackerV2 will see a constant loss. When using `torch.amp.GradScaler`, call "
                    "`opt.set_loss(loss)` before `scaler.step(opt)`.",
                    UserWarning,
                    stacklevel=2,
                )
        self._last_loss = loss_val
        pg_lr = float(self.param_groups[0]["lr"])
        if abs(pg_lr - self._engine.lr_mult) > 1e-9:
            self._engine.set_lr_mult(pg_lr)
        self._engine.step(loss_val)
        return ret

    def state_dict(self) -> dict:
        base = super().state_dict()
        base["nwl2_engine"] = self._engine.state_dict()
        base["nwl2_last_loss"] = self._last_loss
        return base

    def load_state_dict(self, state_dict: dict):
        sd = dict(state_dict)
        eng = sd.pop("nwl2_engine", None)
        self._last_loss = float(sd.pop("nwl2_last_loss", 1.0))
        super().load_state_dict(sd)
        if eng is not None:
            self._engine.load_state_dict(eng)


# ==============================================================================
# 4. Persistent On-Policy Pool Meta-Trainer (VeLO-style!)
# ==============================================================================

def _build_diff_stats_v2(
    meta, params, grads, m1_list, m2_list, v_list, rv_list,
    prev_dw_list, prev_prev_dw_list, dw_ema_list,
    t_step: int, device: torch.device, cfg: NWL2Config, ns_steps: int = 5,
):
    b1, b2 = 0.9, 0.99
    bc1 = 1.0 - b1 ** t_step
    bc2 = 1.0 - 0.95 ** t_step
    bcv = 1.0 - b2 ** t_step
    dyn_rows, prepared = [], []
    nm1, nm2, nv, nrv = [], [], [], []

    for m, p, g, m1, m2, v, rv, pdw, ppdw, dema in zip(
        meta, params, grads, m1_list, m2_list, v_list, rv_list, prev_dw_list, prev_prev_dw_list, dw_ema_list
    ):
        gd = torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float()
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
        c_frac = (gf * m1_n.reshape(-1) > 0.0).float().mean() if cfg.use_cautious else torch.zeros((), device=device)
        snr = torch.clamp(m1_rms * inv_g, 0.0, 5.0) / 5.0

        if pdw is not None:
            pdw_rms = torch.sqrt((pdw * pdw).mean() + 1e-16)
            cos_e = F.cosine_similarity(pdw.unsqueeze(0), dema.unsqueeze(0), dim=1, eps=1e-12).squeeze(0)
            cos_p = F.cosine_similarity(pdw.unsqueeze(0), ppdw.unsqueeze(0), dim=1, eps=1e-12).squeeze(0) if ppdw is not None else cos_e
        else:
            pdw_rms = torch.zeros((), device=device)
            cos_p = torch.zeros((), device=device)
            cos_e = torch.zeros((), device=device)

        adam_dir = (m1f / (rmsf + 1e-6)).clamp(-5.0, 5.0)
        s_cond = torch.zeros((), device=device)
        if m["is_muon_eligible"]:
            g_nes = gd + m2_bc * 0.95
            g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
            u_norm, rv_n = normuon_direction(g_2d, rv, beta2=0.95, steps=ns_steps)
            u_flat = u_norm.reshape(-1).float()
            u_rms = torch.sqrt((u_flat * u_flat).mean() + 1e-16)
            u_feat = (u_flat / torch.clamp_min(u_rms, 1e-6)).clamp(-5.0, 5.0)
            base_dir = u_flat
            sc = m["aspect_scale"]
            if cfg.use_spectral_cond:
                x0 = g_2d.float()
                if x0.size(0) > x0.size(1):
                    x0 = x0.t()
                x0 = x0 / (x0.norm() * 1.01 + 1e-6)
                A0 = x0 @ x0.t()
                s_cond = (A0.norm() / A0.diagonal().sum().clamp_min(1e-6)).clamp(0.0, 1.0)
        else:
            rv_n = rv
            u_feat = adam_dir
            base_dir = adam_dir
            sc = 1.0

        dyn_rows.append(torch.stack([
            torch.clamp(torch.log10(w_rms + 1e-8) / 3.0, -3.0, 2.0),
            torch.clamp(torch.log10(g_rms + 1e-8) / 4.0, -3.0, 2.0),
            torch.clamp(torch.log10(pdw_rms / (w_rms + 1e-8) + 1e-8) / 4.0, -3.0, 2.0),
            cos_p, cos_e,
            torch.clamp(torch.log1p(g_max * inv_g) / 3.0, 0.0, 3.0),
            gz, snr, c_frac, s_cond,
        ]))
        pf = torch.stack([
            torch.asinh(gf * inv_g), torch.asinh(m1f * inv_g), torch.asinh(m2f * inv_g),
            (torch.log10(rmsf * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0),
            adam_dir, (wf / (w_rms + 1e-6)).clamp(-5.0, 5.0),
            torch.tanh(gf * inv_g * 5.0), u_feat,
        ], dim=-1)
        prepared.append((pf, gf, base_dir, wf, sc, m["is_muon_eligible"], m["is_low_rank"] > 0.5))
        nm1.append(m1_n); nm2.append(m2_n); nv.append(v_n); nrv.append(rv_n)

    return torch.stack(dyn_rows, dim=0), prepared, nm1, nm2, nv, nrv


def _make_static_meta(meta: List[dict], device: torch.device, scale_invariant: bool = False) -> torch.Tensor:
    return torch.tensor([
        [m["ndim_norm"], m["is_bias"], m["is_norm"],
         0.0 if scale_invariant else m["log_fan_in"],
         0.0 if scale_invariant else m["log_fan_out"],
         m["rel_depth"], m["log_aspect_clamped"], m["is_low_rank"]]
        for m in meta
    ], dtype=torch.float32, device=device)


def _init_pool_slot(
    spec: dict,
    slot_seed: int,
    device: torch.device,
    prob_no_horizon: float = 0.5,
    max_horizon_range=(150, 1200),
    scale_invariant_meta: bool = False,
):
    torch.manual_seed(slot_seed)
    mdl = spec["factory"]().to(device)
    meta = extract_tensor_meta_v4(mdl)
    trainable_names = [n for n, p in mdl.named_parameters() if p.requires_grad]
    frozen_dict = {n: p.detach() for n, p in mdl.named_parameters() if not p.requires_grad}
    buf_dict = dict(mdl.named_buffers())
    params = [p for n, p in mdl.named_parameters() if p.requires_grad]
    max_h = random.randint(max_horizon_range[0], max_horizon_range[1])
    total_steps = None if (random.random() < prob_no_horizon) else max_h
    return {
        "spec": spec,
        "model": mdl,
        "meta": meta,
        "static": _make_static_meta(meta, device, scale_invariant=scale_invariant_meta),
        "trainable_names": trainable_names,
        "frozen_dict": frozen_dict,
        "buf_dict": buf_dict,
        "params_det": {n: p.detach().clone() for n, p in zip(trainable_names, params)},
        "m1": [torch.zeros_like(p, dtype=torch.float32) for p in params],
        "m2": [torch.zeros_like(p, dtype=torch.float32) for p in params],
        "v": [torch.zeros_like(p, dtype=torch.float32) for p in params],
        "rv": [None for _ in params],
        "pdw": [None for _ in params],
        "ppdw": [None for _ in params],
        "dema": [None for _ in params],
        "tracker": GlobalLossTrackerV2(total_steps=total_steps),
        "hg": None,
        "ht": None,
        "step": 0,
        "max_h": max_h,
        "seed": slot_seed,
    }


def train_nwl2_persistent_pool(
    task_specs: List[dict],
    device: torch.device,
    config: Optional[NWL2Config] = None,
    stage_a_iters: int = 160,
    pool_size: int = 12,
    pool_meta_steps: int = 220,
    unroll_steps: int = 8,
    prob_no_horizon: float = 0.5,
    late_decay_anchor: float = 0.15,
    wd_target: float = 1e-4,
    max_horizon_range: Tuple[int, int] = (150, 1200),
    lr_meta: float = 6e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[NWL2Editor, dict]:
    """
    2-stage NWL-2 trainer:
      Stage A: Clean spectral imitation (Polar-Express NorMuon + Cosine, separate lr_low_rank).
      Stage B: Persistent On-Policy Pool (VeLO-style): live models age 0..max_h guided 100% by
               NWL-2 itself, unrolled for `unroll_steps` on held-out `val_func_loss`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = config or NWL2Config()
    editor = NWL2Editor(cfg).to(device)
    meta_opt = torch.optim.AdamW(editor.parameters(), lr=lr_meta, weight_decay=1e-4)
    total_meta = stage_a_iters + pool_meta_steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(meta_opt, T_max=max(total_meta, 1), eta_min=lr_meta * 0.1)

    t0 = time.perf_counter()
    hist = {
        "n_params": sum(p.numel() for p in editor.parameters()),
        "config": cfg.to_dict(),
        "stage_a": [],
        "stage_b": [],
        "stage_b_no_horizon": [],
        "resets": 0,
    }

    if verbose:
        print(
            f"[NWL-2] Params={hist['n_params']:,} | d={cfg.d_tensor} blk={cfg.n_blocks} "
            f"cautious={cfg.use_cautious} spec_cond={cfg.use_spectral_cond} | "
            f"StageA={stage_a_iters} Pool={pool_size} MetaSteps={pool_meta_steps} K={unroll_steps}",
            flush=True,
        )

    # ---------------- Stage A: Clean Spectral Imitation (Decorrelated Horizon!) ----------------
    # CRITICAL FIX (NWL-2.4): Previously max_h = max(sa // n_tasks, 24) = 24, so Stage A coupled
    # log_step with prog and decayed step_mult to 0.12x by step 20! Now every task gets a real
    # random horizon in [120, 1200] AND random virtual progress prog_a in [0, 0.98], completely
    # decorrelating `prog` from `log_step` and matching NorMuon+Cosine across ALL horizons!
    active = []
    for ti, spec in enumerate(task_specs):
        slot = _init_pool_slot(
            spec, seed + ti * 17, device, prob_no_horizon=0.0,
            max_horizon_range=(120, 1200),
            scale_invariant_meta=cfg.scale_invariant_meta,
        )
        active.append(slot)

    for it in range(1, stage_a_iters + 1):
        slot = active[it % len(active)]
        slot["step"] += 1
        mdl = slot["model"]
        pdict_req = {n: p.detach().clone().requires_grad_(True) for n, p in slot["params_det"].items()}
        full_d = {**slot["frozen_dict"], **pdict_req, **slot["buf_dict"]}
        loss = slot["spec"]["func_loss"](mdl, full_d, slot["step"])
        plist = [pdict_req[n] for n in slot["trainable_names"]]
        grads = torch.autograd.grad(loss, plist, allow_unused=True)
        loss_val = float(loss.detach().item())

        dyn, prepared, nm1, nm2, nv, nrv = _build_diff_stats_v2(
            slot["meta"], plist, grads,
            slot["m1"], slot["m2"], slot["v"], slot["rv"],
            slot["pdw"], slot["ppdw"], slot["dema"],
            slot["step"], device, cfg,
        )
        g_w = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in plist) + 1e-16)
        g_dw = math.sqrt(sum(float(d.pow(2).sum().item()) for d in slot["pdw"] if d is not None) + 1e-16)
        # Decorrelate `prog` and `log_step` on every Stage A iteration!
        if random.random() < 0.25:
            # noH mode (`total_steps=None`): target healthy peak LR so noH never starts collapsed
            slot["tracker"].total_steps = None
            virt_step = random.randint(1, 1000)
            prog_a = 0.0
            cos_decay = 0.85
        else:
            t_h = random.choice([80, 120, 150, 200, 350, 500, 800, 1000, 1200, 3000])
            prog_a = random.uniform(0.0, 0.98)
            virt_step = max(1, int(prog_a * t_h))
            slot["tracker"].total_steps = t_h
            cos_decay = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_a))
        slot["tracker"].step = virt_step - 1
        g_feat = slot["tracker"].update_and_get_features(loss_val, g_dw, g_w, device)
        t_feats = torch.cat([dyn, slot["static"]], dim=-1)

        meta_opt.zero_grad(set_to_none=True)
        ctrl, nhg, nht = editor.forward_controllers(
            g_feat, t_feats,
            slot["hg"].detach() if slot["hg"] is not None else None,
            slot["ht"].detach() if slot["ht"] is not None else None,
        )

        im_loss = torch.zeros((), device=device)
        wd_aux_loss = torch.zeros((), device=device)
        targets = []
        for tid, (pf, gf, base_dir, wf, sc, is_2d, is_lr) in enumerate(prepared):
            pred = editor.apply_micro_mlp(
                pf, gf, ctrl["gamma"][tid], ctrl["beta"][tid],
                ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid], ctrl["c_gate"][tid],
                is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf, shape_scale=sc, is_low_rank=is_lr,
            )
            if is_lr and is_2d:
                tlr = cfg.init_lr_low_rank * cos_decay
            else:
                tlr = (cfg.init_lr_2d if is_2d else cfg.init_lr_1d) * cos_decay
            m_tid = slot["meta"][tid]
            is_bias_or_norm = (m_tid["is_bias"] > 0.5) or (m_tid["is_norm"] > 0.5)
            wd_t = 0.0 if is_bias_or_norm else wd_target
            tgt = -tlr * sc * base_dir - (wd_t * tlr) * wf
            denom = tgt.pow(2).mean().detach() + 1e-6
            im_loss = im_loss + (F.mse_loss(pred, tgt) / denom).clamp_max(2.0)
            if wd_target > 1e-3:
                wd_tgt_g = min(wd_t * cos_decay, cfg.max_wd * 0.95)
                wd_aux_loss = wd_aux_loss + ((ctrl["g_wd"][tid] - wd_tgt_g) / max(wd_target, 1e-3)) ** 2
            targets.append(tgt.detach())
        im_loss = im_loss / max(len(prepared), 1)
        if wd_target > 1e-3:
            im_loss = im_loss + 0.05 * (wd_aux_loss / max(len(prepared), 1))
        im_loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        meta_opt.step()
        sched.step()

        with torch.no_grad():
            for i, (n, tgt) in enumerate(zip(slot["trainable_names"], targets)):
                p0 = slot["params_det"][n]
                slot["params_det"][n] = p0 + tgt.view_as(p0).to(p0.dtype)
                slot["dema"][i] = tgt.clone() if slot["dema"][i] is None else (0.85 * slot["dema"][i] + 0.15 * tgt)
                slot["ppdw"][i] = slot["pdw"][i]
                slot["pdw"][i] = tgt
        slot["m1"], slot["m2"], slot["v"], slot["rv"] = nm1, nm2, nv, nrv
        slot["hg"], slot["ht"] = nhg.detach(), nht.detach()
        hist["stage_a"].append(float(im_loss.item()))
        if verbose and (it == 1 or it % max(stage_a_iters // 4, 1) == 0):
            print(f"  [A {it:3d}/{stage_a_iters}] task={slot['spec']['name']:<16} im_loss={im_loss.item():.4f}", flush=True)

    # ---------------- Stage B: Persistent On-Policy Pool (Staggered Real Ages!) ----------------
    if pool_meta_steps <= 0:
        hist["train_sec"] = round(time.perf_counter() - t0, 1)
        hist["lr_2d"] = float(torch.exp(editor.log_lr_2d).item())
        hist["lr_low_rank"] = float(torch.exp(editor.log_lr_low_rank).item())
        hist["lr_1d"] = float(torch.exp(editor.log_lr_1d).item())
        return editor, hist

    if verbose:
        print(f"[NWL-2] Stage B Persistent Pool: {pool_size} live slots, {pool_meta_steps} meta-steps, K={unroll_steps}...", flush=True)

    # Lower meta-LR gently for Stage B unrolled gradients (prevents noisy jumps in 2-block Transformer!)
    for pg in meta_opt.param_groups:
        pg["lr"] = lr_meta * 0.35

    stagger_ages = [0, 0, 15, 35, 70, 120, 180, 260, 380, 520, 700, 900]
    pool = []
    for i in range(pool_size):
        spec = task_specs[i % len(task_specs)]
        sl = _init_pool_slot(
            spec, seed + 5000 + i * 97, device, prob_no_horizon=prob_no_horizon,
            max_horizon_range=max_horizon_range, scale_invariant_meta=cfg.scale_invariant_meta,
        )
        init_age = stagger_ages[i % len(stagger_ages)]
        if sl["max_h"] <= init_age + 20:
            sl["max_h"] = init_age + random.randint(100, 400)
            if sl["tracker"].total_steps is not None:
                sl["tracker"].total_steps = sl["max_h"]
        # Pre-warm slot with NorMuon+Cosine up to `init_age` so pool spans early/mid/late from meta-step 1!
        if init_age > 0:
            mdl = sl["model"]
            with torch.no_grad():
                for n, p in mdl.named_parameters():
                    if n in sl["params_det"]:
                        p.copy_(sl["params_det"][n])
            w_opt = build_normuon_optimizer(mdl, muon_lr=0.016, adam_lr=0.0022, wd=wd_target, ns_steps=5)
            base_wl = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in w_opt.param_groups]
            t_ref = max(sl["max_h"], init_age + 1)
            for ws in range(1, init_age + 1):
                c_m = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(ws / t_ref, 1.0)))
                for g, blr in zip(w_opt.param_groups, base_wl):
                    if g.get("use_muon", False):
                        g["muon_lr"] = blr * c_m
                    else:
                        g["adam_lr"] = blr * c_m
                w_opt.zero_grad(set_to_none=True)
                wl = sl["spec"]["func_loss"](mdl, {**sl["frozen_dict"], **dict(mdl.named_parameters()), **sl["buf_dict"]}, ws)
                wl.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                w_opt.step()
            with torch.no_grad():
                sl["params_det"] = {n: p.detach().clone() for n, p in mdl.named_parameters() if n in sl["params_det"]}
            sl["step"] = init_age
            sl["tracker"].step = init_age
            sl["tracker"].best_loss = float(wl.detach().item())
            sl["tracker"].ema_short = sl["tracker"].best_loss
            sl["tracker"].ema_long = sl["tracker"].best_loss
            sl["tracker"].prev_loss = sl["tracker"].best_loss
        pool.append(sl)

    editor.train()
    reset_counter = 0
    for ms in range(1, pool_meta_steps + 1):
        slot_idx = (ms - 1) % pool_size
        sl = pool[slot_idx]
        mdl = sl["model"]
        val_fl = sl["spec"].get("val_func_loss", sl["spec"]["func_loss"])

        pdict = {n: p.detach().clone().requires_grad_(True) for n, p in sl["params_det"].items()}
        m1, m2, v, rv = list(sl["m1"]), list(sl["m2"]), list(sl["v"]), list(sl["rv"])
        pdw, ppdw, dema = list(sl["pdw"]), list(sl["ppdw"]), list(sl["dema"])
        hg = None if sl["hg"] is None else sl["hg"].detach()
        ht = None if sl["ht"] is None else sl["ht"].detach()

        # Paired probe key: evaluates l0_val and meta_val on the EXACT SAME held-out probe batch(es)
        # to eliminate random-batch noise that causes greedy short-horizon LR shrinkage!
        probe_key = 100000 + ms
        with torch.no_grad():
            l0_val = float(val_fl(mdl, {**sl["frozen_dict"], **pdict, **sl["buf_dict"]}, probe_key).item())

        if not math.isfinite(l0_val) or l0_val > 20.0:
            reset_counter += 1
            hist["resets"] += 1
            new_spec = task_specs[(slot_idx + reset_counter) % len(task_specs)]
            pool[slot_idx] = _init_pool_slot(
                new_spec, seed + 10000 + reset_counter * 131, device, prob_no_horizon=prob_no_horizon,
                max_horizon_range=max_horizon_range, scale_invariant_meta=cfg.scale_invariant_meta,
            )
            continue

        meta_opt.zero_grad(set_to_none=True)
        last_step_mult_mean = None
        cur_step = sl["step"]
        for k in range(1, unroll_steps + 1):
            cur_step += 1
            full_d = {**sl["frozen_dict"], **pdict, **sl["buf_dict"]}
            l_k = sl["spec"]["func_loss"](mdl, full_d, cur_step)
            plist = [pdict[n] for n in sl["trainable_names"]]
            grads = torch.autograd.grad(l_k, plist, create_graph=False, allow_unused=True)

            dyn, prep, m1, m2, v, rv = _build_diff_stats_v2(
                sl["meta"], plist, grads, m1, m2, v, rv, pdw, ppdw, dema, cur_step, device, cfg,
            )
            gw = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in plist) + 1e-16)
            gdw = math.sqrt(sum(float(d.pow(2).sum().item()) for d in pdw if d is not None) + 1e-16)
            g_feat = sl["tracker"].update_and_get_features(float(l_k.detach().item()), gdw, gw, device)
            ctrl, hg, ht = editor.forward_controllers(g_feat, torch.cat([dyn, sl["static"]], dim=-1), hg, ht)
            last_step_mult_mean = ctrl["step_mult"].mean()

            new_dict = {}
            new_pdw, new_dema = [], []
            for tid, (n, (pf, gf, base_dir, wf, sc, is_2d, is_lr)) in enumerate(zip(sl["trainable_names"], prep)):
                dw = editor.apply_micro_mlp(
                    pf, gf, ctrl["gamma"][tid], ctrl["beta"][tid],
                    ctrl["g_base"][tid], ctrl["g_wd"][tid], ctrl["step_mult"][tid], ctrl["c_gate"][tid],
                    is_matrix_2d=is_2d, base_dir=base_dir, w_flat=wf, shape_scale=sc, is_low_rank=is_lr,
                )
                dw_t = dw.view_as(pdict[n]).to(pdict[n].dtype)
                new_dict[n] = pdict[n] + dw_t
                dw_det = dw.detach()
                new_pdw.append(dw_det)
                new_dema.append(dw_det.clone() if dema[tid] is None else (0.85 * dema[tid] + 0.15 * dw_det))
            pdict = new_dict
            ppdw = pdw
            pdw, dema = new_pdw, new_dema

        meta_val = val_fl(mdl, {**sl["frozen_dict"], **pdict, **sl["buf_dict"]}, probe_key)
        rel_meta = ((meta_val - l0_val) / (abs(l0_val) + 1e-4)).clamp(-1.0, 1.0)

        # Smooth full-horizon cosine prior ONLY when total_steps is known (leaves total_steps=None 100% free!)
        if late_decay_anchor > 0.0 and sl["tracker"].total_steps is not None and last_step_mult_mean is not None:
            prog_b = min(float(cur_step) / float(max(sl["tracker"].total_steps, 1)), 1.0)
            tgt_m = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog_b))
            rel_meta = rel_meta + late_decay_anchor * ((last_step_mult_mean - tgt_m) ** 2)

        if torch.isfinite(rel_meta) and float(rel_meta.item()) < 5.0:
            rel_meta.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
            meta_opt.step()
            sched.step()
            rv_val = float(rel_meta.item())
            hist["stage_b"].append(rv_val)
            if sl["tracker"].total_steps is None:
                hist["stage_b_no_horizon"].append(rv_val)
            # Advance live pool slot strictly ON-POLICY!
            sl["params_det"] = {n: p.detach() for n, p in pdict.items()}
            sl["m1"], sl["m2"], sl["v"], sl["rv"] = [x.detach() for x in m1], [x.detach() for x in m2], [x.detach() for x in v], [None if x is None else x.detach() for x in rv]
            sl["pdw"], sl["ppdw"], sl["dema"] = pdw, ppdw, dema
            sl["hg"], sl["ht"] = hg.detach(), ht.detach()
            sl["step"] = cur_step
            mv_f = float(meta_val.detach().item())
        else:
            meta_opt.zero_grad(set_to_none=True)
            mv_f = float("nan")

        if not math.isfinite(mv_f) or mv_f > 20.0 or sl["step"] >= sl["max_h"]:
            reset_counter += 1
            hist["resets"] += 1
            new_spec = task_specs[(slot_idx + reset_counter) % len(task_specs)]
            pool[slot_idx] = _init_pool_slot(
                new_spec, seed + 10000 + reset_counter * 131, device, prob_no_horizon=prob_no_horizon,
                max_horizon_range=max_horizon_range, scale_invariant_meta=cfg.scale_invariant_meta,
            )

        if verbose and (ms == 1 or ms % max(pool_meta_steps // 6, 1) == 0):
            hz_tag = "noH" if sl["tracker"].total_steps is None else f"H={sl['tracker'].total_steps}"
            print(
                f"  [B {ms:3d}/{pool_meta_steps}] slot={slot_idx:2d} {sl['spec']['name']:<14} "
                f"step={cur_step:4d} ({hz_tag:<6}) rel_dL={float(rel_meta.item()):+.4f} resets={hist['resets']}",
                flush=True,
            )

    hist["train_sec"] = round(time.perf_counter() - t0, 1)
    hist["lr_2d"] = float(torch.exp(editor.log_lr_2d).item())
    hist["lr_low_rank"] = float(torch.exp(editor.log_lr_low_rank).item())
    hist["lr_1d"] = float(torch.exp(editor.log_lr_1d).item())
    return editor, hist
