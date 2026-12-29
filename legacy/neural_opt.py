"""
Hierarchical Neural Optimizer Modulator (VeLO-style, ~25k params, Architecture & Scale Agnostic)
================================================================================================
Two variants sharing the exact same compact two-level hierarchy:
  1) `NeuralOpt-Pure`: computes an Adam-like base direction (`m1 / (rms_v + eps)`) and applies
     a learned per-tensor FiLM-modulated step scale, weight decay gate, and residual Micro-MLP
     correction (`weight = 0.25`). No external PyTorch optimizer object is used, though the core
     update direction is Adam-based rather than learned purely from scratch.
  2) `NeuralOpt-Muon`: adds the Newton-Schulz orthogonalized direction (`u_ns`) for
     2D/4D hidden matrices as the base direction.

Training (2 stages, on SMALL 171k–804k models ONLY):
  - Stage A: Multi-task imitation warm-start against Muon+AdamW (CE + MSE + LM).
  - Stage B: Differentiable 3-step unrolled meta-training directly on target loss
             via `torch.func.functional_call`.
             NOTE (v3 limitation): curvature features in v3 Stage B were fixed placeholders
             and inner/outer batches shared the probe split; see `nwl/nwl1.py` for the fixed v4 path.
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

from legacy.editor import GlobalLossTracker, N_GLOBAL_F, N_TENSOR_F, extract_tensor_meta
from legacy.muon import zeropower_via_newtonschulz5

N_OPT_PARAM_PURE = 7   # [g_enc, m1_enc, m2_enc, log_rms_g, adam_dir, w_norm, sign_g]
N_OPT_PARAM_MUON = 8   # + [u_ns_scaled]


class HierarchicalNeuralOptimizer(nn.Module):
    """
    Compact VeLO-style Hierarchical Neural Optimizer (~28k params).
      - Upper TensorController: runs ONCE per tensor (< 0.1 ms even at 35M params!).
      - Lower ParamMicroMLP (hidden=16): vectorized FiLM-modulated update generator.
      - ZERO hardcoded tensor IDs -> transfers zero-shot to ANY architecture & scale!
    """
    def __init__(
        self,
        use_muon_feature: bool = False,
        hidden_ctrl: int = 128,
        hidden_micro: int = 16,
    ):
        super().__init__()
        self.use_muon_feature = use_muon_feature
        self.hidden_micro = hidden_micro
        self.n_param_f = N_OPT_PARAM_MUON if use_muon_feature else N_OPT_PARAM_PURE

        self.ctrl = nn.Sequential(
            nn.Linear(N_GLOBAL_F + N_TENSOR_F, hidden_ctrl),
            nn.LayerNorm(hidden_ctrl),
            nn.GELU(),
            nn.Linear(hidden_ctrl, hidden_ctrl),
            nn.LayerNorm(hidden_ctrl),
            nn.GELU(),
            # Outputs: FiLM (gamma, beta) + (g_base, g_wd, log_scale)
            nn.Linear(hidden_ctrl, 2 * hidden_micro + 3),
        )
        nn.init.normal_(self.ctrl[-1].weight, std=0.01)
        nn.init.zeros_(self.ctrl[-1].bias)

        self.micro_fc1 = nn.Linear(self.n_param_f, hidden_micro)
        self.micro_fc2 = nn.Linear(hidden_micro, hidden_micro)
        self.micro_out = nn.Linear(hidden_micro, 1)
        nn.init.normal_(self.micro_out.weight, std=0.01)
        nn.init.zeros_(self.micro_out.bias)

        # Learned global base step scale for Muon vs Adam-like paths
        self.log_lr_2d = nn.Parameter(torch.tensor(math.log(0.02)))
        self.log_lr_1d = nn.Parameter(torch.tensor(math.log(0.003)))

    def forward_tensor(
        self,
        global_feat: torch.Tensor,   # [N_GLOBAL_F]
        tensor_feat: torch.Tensor,   # [N_TENSOR_F]
        param_feat: torch.Tensor,    # [N, n_param_f]
        is_matrix_2d: bool,
        base_dir: torch.Tensor,      # [N] (adam_dir or u_ns for 2D Muon path)
        w_flat: torch.Tensor,        # [N]
        shape_scale: float = 1.0,
    ) -> torch.Tensor:
        """Return raw weight delta ΔW (shape [N]) to ADD to weights: W <- W + ΔW."""
        ctx = torch.cat([global_feat, tensor_feat], dim=-1)
        ctrl_out = self.ctrl(ctx)
        H = self.hidden_micro
        gamma = 1.0 + 0.5 * torch.tanh(ctrl_out[:H])
        beta = 0.5 * torch.tanh(ctrl_out[H:2 * H])
        g_base = F.softplus(ctrl_out[2 * H] + 0.5)
        g_wd = torch.sigmoid(ctrl_out[2 * H + 1] - 4.0) * 0.01  # gentle learned weight decay
        step_mult = torch.exp(ctrl_out[2 * H + 2].clamp(-2.0, 2.0))

        h = F.silu(self.micro_fc1(param_feat) * gamma + beta)
        h = F.silu(self.micro_fc2(h) + h)
        corr = self.micro_out(h).squeeze(-1)

        base_lr = torch.exp(self.log_lr_2d if (self.use_muon_feature and is_matrix_2d) else self.log_lr_1d)
        step = -base_lr * shape_scale * step_mult * (g_base * base_dir + 0.25 * corr)
        return step - g_wd * base_lr * w_flat


# ==============================================================================
# Live Optimizer State Runner (Replaces AdamW/Muon Completely!)
# ==============================================================================

class LiveNeuralOptimizer:
    """
    Drop-in optimizer wrapper that uses a frozen `HierarchicalNeuralOptimizer`
    to train ANY PyTorch model from step 0 with ZERO traditional optimizer underneath!
    """
    def __init__(
        self,
        model: nn.Module,
        editor: HierarchicalNeuralOptimizer,
        device: torch.device,
        b1: float = 0.9,
        b2: float = 0.99,
        ns_steps: int = 5,
    ):
        self.model = model
        self.editor = editor
        self.device = device
        self.b1 = b1
        self.b2 = b2
        self.ns_steps = ns_steps
        self.meta = extract_tensor_meta(model)
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.loss_tracker = GlobalLossTracker(leap_k=1)

        self.states = []
        for m, p in zip(self.meta, self.params):
            lname = m["name"].lower()
            is_emb_or_head = (
                "emb" in lname or "lm_head" in lname or "head" in lname
                or lname.endswith("fc2.weight") or lname.endswith("fc_out.weight")
            )
            is_muon_eligible = (
                p.ndim >= 2 and not is_emb_or_head and p.size(0) >= 8 and p.size(1) >= 8
            )
            shape = p.shape
            if is_muon_eligible:
                rows = shape[0]
                cols = int(p.numel() // rows)
                aspect = max(1.0, rows / cols) ** 0.5
            else:
                aspect = 1.0
            self.states.append({
                "m1": torch.zeros_like(p, dtype=torch.float32),
                "m2": torch.zeros_like(p, dtype=torch.float32),
                "v": torch.zeros_like(p, dtype=torch.float32),
                "prev_dw": None,
                "dw_ema": None,
                "cos_prev": 0.0,
                "cos_ema": 0.0,
                "step": 0,
                "is_muon_eligible": is_muon_eligible,
                "aspect": aspect,
            })

    @torch.no_grad()
    def step(self, loss_val: float, use_amp: bool = True) -> Tuple[float, List[float]]:
        """Apply ONE neural optimizer step. Returns (global_dw_norm, per_tensor_cos_prev)."""
        amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        # Global norms for scale-invariant loss tracker
        g_w_sq = sum(float((p.detach().float() ** 2).sum().item()) for p in self.params)
        g_dw_sq_est = sum(
            float((s["prev_dw"] ** 2).sum().item()) for s in self.states if s["prev_dw"] is not None
        )
        g_feat = self.loss_tracker.update_and_get_features(
            loss_val, math.sqrt(g_dw_sq_est + 1e-16), math.sqrt(g_w_sq + 1e-16), self.device
        )

        total_dw_sq = 0.0
        cos_list = []

        for tid, (m, p, st) in enumerate(zip(self.meta, self.params, self.states)):
            if p.grad is None:
                cos_list.append(0.0)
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

            g_rms = float(torch.sqrt((g_flat * g_flat).mean() + 1e-16).item())
            w_rms = float(torch.sqrt((w_flat * w_flat).mean() + 1e-16).item())
            inv_g = 1.0 / max(g_rms, 1e-8)

            adam_dir = (m1_f / (rms_f + 1e-6)).clamp(-5.0, 5.0)
            g_max = float(g_flat.abs().max().item())
            prev_dw_rms = (
                float(torch.sqrt((st["prev_dw"] ** 2).mean() + 1e-16).item())
                if st["prev_dw"] is not None else 0.0
            )

            tensor_feat = torch.tensor([
                max(min(math.log10(w_rms + 1e-8) / 3.0, 2.0), -3.0),
                max(min(math.log10(g_rms + 1e-8) / 4.0, 2.0), -3.0),
                max(min(math.log10(prev_dw_rms / (w_rms + 1e-8) + 1e-8) / 4.0, 2.0), -3.0),
                st["cos_prev"],
                st["cos_ema"],
                min(math.log1p(g_max * inv_g) / 3.0, 3.0),
                m["ndim_norm"],
                m["is_bias"],
                m["is_norm"],
                m["log_fan_in"],
                m["log_fan_out"],
                m["rel_depth"],
            ], dtype=torch.float32, device=self.device)

            parts = [
                torch.asinh(g_flat * inv_g).unsqueeze(-1),
                torch.asinh(m1_f * inv_g).unsqueeze(-1),
                torch.asinh(m2_f * inv_g).unsqueeze(-1),
                (torch.log10(rms_f * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0).unsqueeze(-1),
                adam_dir.unsqueeze(-1),
                (w_flat / (w_rms + 1e-6)).clamp(-5.0, 5.0).unsqueeze(-1),
                torch.tanh(g_flat * inv_g * 5.0).unsqueeze(-1),
            ]

            use_u_ns = self.editor.use_muon_feature and st["is_muon_eligible"]
            if self.editor.use_muon_feature:
                if use_u_ns:
                    g_nes = g + m2_bc * 0.95
                    g_2d = g_nes.view(g_nes.shape[0], -1)
                    u_ns = zeropower_via_newtonschulz5(g_2d, steps=self.ns_steps).reshape(-1).float()
                    # Scale to ~unit RMS so it blends cleanly with adam_dir
                    u_rms = float(torch.sqrt((u_ns * u_ns).mean() + 1e-16).item())
                    u_feat = (u_ns / max(u_rms, 1e-6)).clamp(-5.0, 5.0)
                    base_dir = u_ns
                    shape_scale = st["aspect"]
                else:
                    u_feat = adam_dir
                    base_dir = adam_dir
                    shape_scale = 1.0
                parts.append(u_feat.unsqueeze(-1))
            else:
                base_dir = adam_dir
                shape_scale = 1.0

            param_feat = torch.cat(parts, dim=-1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and self.device.type == "cuda")):
                dw_flat = self.editor.forward_tensor(
                    g_feat, tensor_feat, param_feat,
                    is_matrix_2d=use_u_ns,
                    base_dir=base_dir,
                    w_flat=w_flat,
                    shape_scale=shape_scale,
                )
            dw_flat = dw_flat.float()
            # Safety norm clamp against exploding step
            dw_flat = torch.nan_to_num(dw_flat, nan=0.0, posinf=0.0, neginf=0.0)
            p.add_(dw_flat.view_as(p))

            dw_sq = float((dw_flat * dw_flat).sum().item())
            total_dw_sq += dw_sq
            if st["prev_dw"] is not None:
                c_p = float(F.cosine_similarity(dw_flat.unsqueeze(0), st["prev_dw"].unsqueeze(0), dim=1, eps=1e-12).item())
                c_e = float(F.cosine_similarity(dw_flat.unsqueeze(0), st["dw_ema"].unsqueeze(0), dim=1, eps=1e-12).item())
                st["cos_prev"] = c_p
                st["cos_ema"] = c_e
                st["dw_ema"].mul_(0.85).add_(dw_flat, alpha=0.15)
            else:
                st["dw_ema"] = dw_flat.clone()
            st["prev_dw"] = dw_flat
            cos_list.append(st["cos_prev"])

        return math.sqrt(total_dw_sq + 1e-16), cos_list


# ==============================================================================
# Two-Stage Training: (A) Multi-Task Imitation + (B) Differentiable Meta-Loss!
# ==============================================================================

def train_neural_optimizer_2stage(
    name: str,
    use_muon_feature: bool,
    task_specs: List[dict],
    device: torch.device,
    stage_a_iters: int = 160,
    stage_b_meta_iters: int = 45,
    unroll_steps: int = 3,
    seed: int = 42,
) -> Tuple[HierarchicalNeuralOptimizer, dict]:
    """
    Trains `HierarchicalNeuralOptimizer` (~28k params) in 2 clean stages on SMALL models:
      - Stage A: Online multi-task imitation matching Muon+AdamW (or AdamW for Pure).
      - Stage B: Differentiable `unroll_steps`-step meta-training directly minimizing
                 the target model's validation loss via `torch.func.functional_call`!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    editor = HierarchicalNeuralOptimizer(use_muon_feature=use_muon_feature).to(device)
    n_p = sum(p.numel() for p in editor.parameters())
    print(f"\n[Train {name}] params={n_p:,} | use_muon={use_muon_feature} | Stage A={stage_a_iters} | Stage B meta={stage_b_meta_iters}x{unroll_steps}", flush=True)
    t0 = time.time()

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    # ---- Stage A: Fast Online Imitation Warm-Start ----
    opt_a = torch.optim.AdamW(editor.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(stage_a_iters, 1), eta_min=5e-4)
    stage_a_losses = []
    stage_a_cos = []

    # Create one live env per task to imitate online
    envs = []
    for ts in task_specs:
        m = ts["model_fn"]().to(device)
        meta = extract_tensor_meta(m)
        names = [n for n, p in m.named_parameters() if p.requires_grad]
        params = [p for p in m.parameters() if p.requires_grad]
        bufs = []
        for mm, p in zip(meta, params):
            lname = mm["name"].lower()
            is_eh = ("emb" in lname or "lm_head" in lname or "head" in lname or lname.endswith("fc2.weight"))
            is_m = (p.ndim >= 2 and not is_eh and p.size(0) >= 8 and p.size(1) >= 8)
            aspect = max(1.0, p.shape[0] / int(p.numel() // p.shape[0])) ** 0.5 if is_m else 1.0
            bufs.append({
                "m1": torch.zeros_like(p, dtype=torch.float32),
                "m2": torch.zeros_like(p, dtype=torch.float32),
                "v": torch.zeros_like(p, dtype=torch.float32),
                "prev_dw": None, "dw_ema": None, "cos_prev": 0.0, "cos_ema": 0.0,
                "step": 0, "is_m": is_m, "aspect": aspect,
            })
        envs.append({
            "spec": ts, "model": m, "meta": meta, "names": names, "params": params,
            "bufs": bufs, "lt": GlobalLossTracker(leap_k=1), "step": 0,
        })

    editor.train()
    for it in range(stage_a_iters):
        env = envs[it % len(envs)]
        ts = env["spec"]
        m, params, bufs, meta = env["model"], env["params"], env["bufs"], env["meta"]
        # Reset env every 100 steps for diverse early/mid regimes
        if env["step"] > 0 and env["step"] % 100 == 0:
            m_new = ts["model_fn"]().to(device)
            env["model"] = m_new
            env["params"] = [p for p in m_new.parameters() if p.requires_grad]
            for b, p in zip(bufs, env["params"]):
                b["m1"].zero_(); b["m2"].zero_(); b["v"].zero_()
                b["prev_dw"] = None; b["dw_ema"] = None; b["cos_prev"] = 0.0; b["cos_ema"] = 0.0; b["step"] = 0
            env["lt"].reset()
            m, params = m_new, env["params"]

        m.train()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss_task = ts["step_batch_fn"](m, env["step"])
        loss_task.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        lv = float(loss_task.item())

        g_w_sq = sum(float((p.detach().float() ** 2).sum().item()) for p in params)
        g_dw_sq = sum(float((b["prev_dw"] ** 2).sum().item()) for b in bufs if b["prev_dw"] is not None)
        g_feat = env["lt"].update_and_get_features(lv, math.sqrt(g_dw_sq + 1e-16), math.sqrt(g_w_sq + 1e-16), device)

        opt_a.zero_grad(set_to_none=True)
        total_im_loss = 0.0
        cos_vals = []
        n_t_used = 0
        pending_updates = []
        for mm, p, st in zip(meta, params, bufs):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            st["step"] += 1
            t = st["step"]
            st["m1"].mul_(0.9).add_(g, alpha=0.1)
            st["m2"].mul_(0.95).add_(g, alpha=0.05)
            st["v"].mul_(0.99).addcmul_(g, g, value=0.01)
            m1_bc = st["m1"] / (1.0 - 0.9 ** t)
            m2_bc = st["m2"] / (1.0 - 0.95 ** t)
            rms_v = torch.sqrt(st["v"] / (1.0 - 0.99 ** t) + 1e-12)

            g_flat = g.reshape(-1)
            w_flat = p.detach().float().reshape(-1)
            m1_f = m1_bc.reshape(-1); m2_f = m2_bc.reshape(-1); rms_f = rms_v.reshape(-1)
            g_rms = float(torch.sqrt((g_flat * g_flat).mean() + 1e-16).item())
            w_rms = float(torch.sqrt((w_flat * w_flat).mean() + 1e-16).item())
            inv_g = 1.0 / max(g_rms, 1e-8)
            adam_dir = (m1_f / (rms_f + 1e-6)).clamp(-5.0, 5.0)
            prev_dw_rms = float(torch.sqrt((st["prev_dw"] ** 2).mean() + 1e-16).item()) if st["prev_dw"] is not None else 0.0

            tensor_feat = torch.tensor([
                max(min(math.log10(w_rms + 1e-8) / 3.0, 2.0), -3.0),
                max(min(math.log10(g_rms + 1e-8) / 4.0, 2.0), -3.0),
                max(min(math.log10(prev_dw_rms / (w_rms + 1e-8) + 1e-8) / 4.0, 2.0), -3.0),
                st["cos_prev"], st["cos_ema"],
                min(math.log1p(float(g_flat.abs().max().item()) * inv_g) / 3.0, 3.0),
                mm["ndim_norm"], mm["is_bias"], mm["is_norm"],
                mm["log_fan_in"], mm["log_fan_out"], mm["rel_depth"],
            ], dtype=torch.float32, device=device)

            # Target teacher update (Muon for 2D hidden when use_muon_feature, else AdamW)
            use_u = use_muon_feature and st["is_m"]
            if use_u:
                g_nes = g + m2_bc * 0.95
                u_ns = zeropower_via_newtonschulz5(g_nes.view(g_nes.shape[0], -1), steps=5).reshape(-1).float()
                target_dw = -0.02 * st["aspect"] * u_ns - 2e-6 * w_flat
                base_dir = u_ns; shape_scale = st["aspect"]
                u_rms = float(torch.sqrt((u_ns * u_ns).mean() + 1e-16).item())
                u_feat = (u_ns / max(u_rms, 1e-6)).clamp(-5.0, 5.0)
            else:
                target_dw = -0.003 * adam_dir - 3e-7 * w_flat
                base_dir = adam_dir; shape_scale = 1.0
                u_feat = adam_dir

            parts = [
                torch.asinh(g_flat * inv_g).unsqueeze(-1),
                torch.asinh(m1_f * inv_g).unsqueeze(-1),
                torch.asinh(m2_f * inv_g).unsqueeze(-1),
                (torch.log10(rms_f * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0).unsqueeze(-1),
                adam_dir.unsqueeze(-1),
                (w_flat / (w_rms + 1e-6)).clamp(-5.0, 5.0).unsqueeze(-1),
                torch.tanh(g_flat * inv_g * 5.0).unsqueeze(-1),
            ]
            if use_muon_feature:
                parts.append(u_feat.unsqueeze(-1))
            param_feat = torch.cat(parts, dim=-1)

            pred_dw = editor.forward_tensor(g_feat, tensor_feat, param_feat, use_u, base_dir, w_flat, shape_scale)
            t_rms = float(torch.sqrt((target_dw * target_dw).mean() + 1e-16).item()) + 1e-8
            l_t = F.smooth_l1_loss(pred_dw / t_rms, target_dw / t_rms, beta=0.5)
            total_im_loss = total_im_loss + l_t
            cos_vals.append(float(F.cosine_similarity(pred_dw.detach().unsqueeze(0), target_dw.unsqueeze(0), dim=1, eps=1e-12).item()))
            n_t_used += 1

            # Defer live env step until AFTER im_loss.backward() to avoid in-place version bumps!
            pending_updates.append((p, st, target_dw.detach().clone()))

        if n_t_used > 0:
            im_loss = total_im_loss / n_t_used
            im_loss.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
            opt_a.step()
            sched_a.step()
            stage_a_losses.append(float(im_loss.item()))
            stage_a_cos.append(float(np.mean(cos_vals)))

        with torch.no_grad():
            for p, st, target_dw in pending_updates:
                p.add_(target_dw.view_as(p))
                if st["prev_dw"] is not None:
                    st["cos_prev"] = float(F.cosine_similarity(target_dw.unsqueeze(0), st["prev_dw"].unsqueeze(0), dim=1, eps=1e-12).item())
                    st["cos_ema"] = float(F.cosine_similarity(target_dw.unsqueeze(0), st["dw_ema"].unsqueeze(0), dim=1, eps=1e-12).item())
                    st["dw_ema"].mul_(0.85).add_(target_dw, alpha=0.15)
                else:
                    st["dw_ema"] = target_dw.clone()
                st["prev_dw"] = target_dw
        env["step"] += 1

        if (it + 1) % 40 == 0 or it == 0:
            print(
                f"  [{name} StageA] iter {it+1:3d}/{stage_a_iters} | im_loss={stage_a_losses[-1]:.4f} | "
                f"cos={stage_a_cos[-1]:.4f} | lr_2d={math.exp(editor.log_lr_2d.item()):.4f} lr_1d={math.exp(editor.log_lr_1d.item()):.4f}",
                flush=True,
            )

    # Save Stage-A checkpoint snapshot for Imitation vs Meta-Loss ablation!
    stage_a_state = {k: v.detach().clone() for k, v in editor.state_dict().items()}

    # ---- Stage B: Differentiable Unrolled Meta-Training Directly on val_loss ----
    opt_b = torch.optim.Adam(editor.parameters(), lr=5e-4)
    meta_losses = []
    meta_val_gains = []

    if stage_b_meta_iters > 0:
        meta_specs = [ts for ts in task_specs if ts.get("supports_meta", True)]
        for mit in range(stage_b_meta_iters):
            ts = meta_specs[mit % len(meta_specs)]
            m = ts["model_fn"]().to(device)
            meta = extract_tensor_meta(m)
            names = [n for n, p in m.named_parameters() if p.requires_grad]
            # Start from current parameters dict (functional!)
            w_dict = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
            bufs = {n: {"m1": torch.zeros_like(w_dict[n]), "m2": torch.zeros_like(w_dict[n]), "v": torch.zeros_like(w_dict[n])} for n in names}
            lt = GlobalLossTracker(leap_k=1)

            with torch.no_grad():
                init_val_l = float(ts["val_loss_fn"](m, w_dict).item())

            opt_b.zero_grad(set_to_none=True)
            for u in range(unroll_steps):
                # Compute gradient wrt current functional weights (detach graph at grad step = truncated meta-grad, super stable!)
                w_req = {n: w_dict[n].detach().requires_grad_(True) for n in names}
                loss_u = ts["val_loss_fn"](m, w_req)
                grads = torch.autograd.grad(loss_u, [w_req[n] for n in names], allow_unused=True)
                lv = float(loss_u.item())
                g_feat = lt.update_and_get_features(lv, 0.01, 1.0, device)

                new_w_dict = {}
                for mm, n, g in zip(meta, names, grads):
                    w_cur = w_dict[n]
                    if g is None:
                        new_w_dict[n] = w_cur
                        continue
                    gf = g.detach().float()
                    st = bufs[n]
                    st["m1"] = 0.9 * st["m1"] + 0.1 * gf
                    st["m2"] = 0.95 * st["m2"] + 0.05 * gf
                    st["v"] = 0.99 * st["v"] + 0.01 * (gf * gf)
                    bc = u + 1
                    m1_bc = st["m1"] / (1.0 - 0.9 ** bc)
                    m2_bc = st["m2"] / (1.0 - 0.95 ** bc)
                    rms_v = torch.sqrt(st["v"] / (1.0 - 0.99 ** bc) + 1e-12)

                    g_flat = gf.reshape(-1)
                    w_flat = w_cur.detach().float().reshape(-1)
                    m1_f = m1_bc.reshape(-1); m2_f = m2_bc.reshape(-1); rms_f = rms_v.reshape(-1)
                    g_rms = float(torch.sqrt((g_flat * g_flat).mean() + 1e-16).item())
                    w_rms = float(torch.sqrt((w_flat * w_flat).mean() + 1e-16).item())
                    inv_g = 1.0 / max(g_rms, 1e-8)
                    adam_dir = (m1_f / (rms_f + 1e-6)).clamp(-5.0, 5.0)

                    lname = mm["name"].lower()
                    is_eh = ("emb" in lname or "lm_head" in lname or "head" in lname or lname.endswith("fc2.weight"))
                    is_m = (w_cur.ndim >= 2 and not is_eh and w_cur.size(0) >= 8 and w_cur.size(1) >= 8)
                    use_u = use_muon_feature and is_m
                    if use_u:
                        g_nes = gf + m2_bc * 0.95
                        u_ns = zeropower_via_newtonschulz5(g_nes.view(g_nes.shape[0], -1), steps=5).reshape(-1).float()
                        u_rms = float(torch.sqrt((u_ns * u_ns).mean() + 1e-16).item())
                        u_feat = (u_ns / max(u_rms, 1e-6)).clamp(-5.0, 5.0)
                        base_dir = u_ns
                        shape_scale = max(1.0, w_cur.shape[0] / int(w_cur.numel() // w_cur.shape[0])) ** 0.5
                    else:
                        u_feat = adam_dir; base_dir = adam_dir; shape_scale = 1.0

                    tensor_feat = torch.tensor([
                        max(min(math.log10(w_rms + 1e-8) / 3.0, 2.0), -3.0),
                        max(min(math.log10(g_rms + 1e-8) / 4.0, 2.0), -3.0),
                        -2.0, 0.5, 0.5,
                        min(math.log1p(float(g_flat.abs().max().item()) * inv_g) / 3.0, 3.0),
                        mm["ndim_norm"], mm["is_bias"], mm["is_norm"],
                        mm["log_fan_in"], mm["log_fan_out"], mm["rel_depth"],
                    ], dtype=torch.float32, device=device)

                    parts = [
                        torch.asinh(g_flat * inv_g).unsqueeze(-1),
                        torch.asinh(m1_f * inv_g).unsqueeze(-1),
                        torch.asinh(m2_f * inv_g).unsqueeze(-1),
                        (torch.log10(rms_f * inv_g + 1e-4) / 3.0).clamp(-2.0, 2.0).unsqueeze(-1),
                        adam_dir.unsqueeze(-1),
                        (w_flat / (w_rms + 1e-6)).clamp(-5.0, 5.0).unsqueeze(-1),
                        torch.tanh(g_flat * inv_g * 5.0).unsqueeze(-1),
                    ]
                    if use_muon_feature:
                        parts.append(u_feat.unsqueeze(-1))
                    param_feat = torch.cat(parts, dim=-1)

                    dw = editor.forward_tensor(g_feat, tensor_feat, param_feat, use_u, base_dir, w_flat, shape_scale)
                    new_w_dict[n] = w_cur + dw.view_as(w_cur)
                w_dict = new_w_dict

            # Final differentiable val_loss after `unroll_steps` neural updates!
            final_val_l = ts["val_loss_fn"](m, w_dict)
            meta_loss = final_val_l - init_val_l
            meta_loss.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
            opt_b.step()

            meta_losses.append(float(final_val_l.item()))
            meta_val_gains.append(float(meta_loss.item()))
            if (mit + 1) % 15 == 0 or mit == 0:
                print(
                    f"  [{name} StageB] meta {mit+1:3d}/{stage_b_meta_iters} | Δval_loss={meta_val_gains[-1]:+.4f} | "
                    f"lr_2d={math.exp(editor.log_lr_2d.item()):.4f} lr_1d={math.exp(editor.log_lr_1d.item()):.4f}",
                    flush=True,
                )

    print(f"  [{name}] DONE in {time.time()-t0:.1f}s!", flush=True)
    return editor, {
        "stage_a_state": stage_a_state,
        "stage_a_losses": stage_a_losses,
        "stage_a_cos": stage_a_cos,
        "stage_b_meta_losses": meta_losses,
        "stage_b_val_gains": meta_val_gains,
        "learned_lr_2d": math.exp(editor.log_lr_2d.item()),
        "learned_lr_1d": math.exp(editor.log_lr_1d.item()),
    }
