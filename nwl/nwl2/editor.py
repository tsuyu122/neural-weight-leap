"""The NWL-2 modulator network and its checkpoint format."""

import json
import math
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from nwl.nwl2.config import NWL2Config, N_GLOBAL_F_V2, N_PARAM_F_V2, N_TENSOR_F_V2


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
    NWL-2 editor (1,004,656 params with the default config, ~4.0 MB in FP32):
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
            # Initialize g_base ≈ 1.0, g_wd ≈ 1e-5, step_mult = 1.0, gentle Cautious gate ≈ 0.05
            self.ctrl_head.bias[2 * H + 0] = 0.0    # 1.0 + 0.35*tanh(0) = 1.0
            self.ctrl_head.bias[2 * H + 1] = -2.0   # sigmoid(-2 + wd_init_bias) * max_wd ≈ 1e-5 with defaults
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


def _nesterov_grad(cfg: NWL2Config, grad: torch.Tensor, m2_raw: torch.Tensor, m2_bc: torch.Tensor) -> torch.Tensor:
    """Nesterov gradient fed to Polar Express. `m2_raw` is the 0.95 EMA of the gradient."""
    if cfg.base_momentum == "sum":
        # EMA(0.95) == 0.05 * sum-buffer, so the sum buffer needs no extra state.
        return grad + m2_raw * (0.95 / 0.05)
    return grad + m2_bc * 0.95


def _make_static_meta(meta: List[dict], device: torch.device, scale_invariant: bool = False) -> torch.Tensor:
    return torch.tensor([
        [m["ndim_norm"], m["is_bias"], m["is_norm"],
         0.0 if scale_invariant else m["log_fan_in"],
         0.0 if scale_invariant else m["log_fan_out"],
         m["rel_depth"], m["log_aspect_clamped"], m["is_low_rank"]]
        for m in meta
    ], dtype=torch.float32, device=device)
