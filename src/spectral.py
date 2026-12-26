"""
Spectral Optimizer Primitives: Polar Express + NorMuon (Safe for Dense, MoE & LoRA!)
====================================================================================
Combines two breakthroughs from the modded-nanogpt optimization track:
  1) Polar Express minimax polynomial coefficients for 5-step polar orthogonalization
     (faster convergence to the matrix sign function than fixed Newton-Schulz coeffs).
  2) NorMuon adaptive row-wise normalization (prevents neuron starvation/blowup on
     tall MLP projections, MoE experts, and thin LoRA adapters).
  3) Safe aspect-ratio scaling: clamps sqrt(rows/cols) <= max_aspect_scale (default 2.0)
     and uses 1.0 for low-rank bottleneck matrices (min(R, C) <= 64, e.g. QLoRA 3072x16).
"""

import math
from typing import Tuple

import torch
import torch.nn as nn

# Polar Express minimax-optimal quintic coefficients for 5 iterations (Amsel et al., 2025)
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.no_grad()
def polar_express_orthogonalize(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Compute approximate polar factor U (U^T U ≈ I) using Polar Express minimax polynomials.
    Works in BF16/FP16 on CUDA and FP32 on CPU.
    """
    assert G.ndim == 2
    dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    if not G.is_cuda:
        dtype = torch.float32
    X = G.to(dtype)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    # Slight safety factor (1.01) ensures singular values stay inside convergence interval
    X = X / (X.norm() * 1.01 + 1e-7)
    n_iter = min(steps, len(POLAR_EXPRESS_COEFFS))
    for i in range(n_iter):
        a, b, c = POLAR_EXPRESS_COEFFS[i]
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


@torch.no_grad()
def safe_aspect_scale(rows: int, cols: int, max_aspect_scale: float = 2.0) -> float:
    """
    Compute safe RMS aspect-ratio scale for matrix updates:
      - Returns 1.0 for thin low-rank adapters / routers (min(rows, cols) <= 64 and ratio >= 4).
      - Otherwise clamps sqrt(max(1.0, rows / cols)) <= max_aspect_scale.
    """
    if min(rows, cols) <= 64 and max(rows, cols) >= 4 * min(rows, cols):
        return 1.0
    raw = max(1.0, rows / max(cols, 1)) ** 0.5
    return min(raw, max_aspect_scale)


@torch.no_grad()
def normuon_direction(
    g_2d: torch.Tensor,
    row_var_state: torch.Tensor = None,
    beta2: float = 0.95,
    steps: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Polar Express orthogonalization + NorMuon adaptive per-row variance normalization.
    Returns (normalized_u_2d, updated_row_var_state).
    """
    u = polar_express_orthogonalize(g_2d, steps=steps).float()
    # Per-row second moment of the orthogonalized update (neuron-wise adaptation)
    row_sq = (u * u).mean(dim=1, keepdim=True)
    if row_var_state is None:
        v = row_sq
    else:
        v = row_var_state.mul(beta2).add_(row_sq, alpha=1.0 - beta2)
    step_scale = torch.rsqrt(v.clamp_min(1e-10))
    u_norm = u * step_scale
    # Preserve overall Frobenius norm comparable to original orthogonalized matrix
    orig_rms = torch.sqrt((u * u).mean() + 1e-12)
    new_rms = torch.sqrt((u_norm * u_norm).mean() + 1e-12)
    u_norm = u_norm * (orig_rms / new_rms.clamp_min(1e-8))
    return u_norm, v


class NorMuonAdamW(torch.optim.Optimizer):
    """
    Hybrid Polar-Express NorMuon + AdamW baseline optimizer (safe for Dense, MoE & LoRA).
    """
    def __init__(
        self,
        param_groups,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_beta2: float = 0.95,
        muon_wd: float = 1e-4,
        ns_steps: int = 5,
        max_aspect_scale: float = 2.0,
        adam_lr: float = 3e-3,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        adam_wd: float = 1e-4,
    ):
        defaults = dict(
            muon_lr=muon_lr,
            muon_momentum=muon_momentum,
            muon_beta2=muon_beta2,
            muon_wd=muon_wd,
            ns_steps=ns_steps,
            max_aspect_scale=max_aspect_scale,
            adam_lr=adam_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            adam_wd=adam_wd,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                lr = group["muon_lr"]
                beta = group["muon_momentum"]
                beta2 = group["muon_beta2"]
                wd = group["muon_wd"]
                ns_steps = group["ns_steps"]
                max_aspect = group["max_aspect_scale"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    g_nes = g.add(buf, alpha=beta)

                    orig_shape = g_nes.shape
                    g_2d = g_nes.view(orig_shape[0], -1) if g_nes.ndim > 2 else g_nes
                    row_v = st.get("row_var")
                    u_norm, new_row_v = normuon_direction(g_2d, row_v, beta2=beta2, steps=ns_steps)
                    st["row_var"] = new_row_v

                    scale = safe_aspect_scale(g_2d.size(0), g_2d.size(1), max_aspect_scale=max_aspect)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u_norm.to(p.dtype).view(orig_shape), alpha=-lr * scale)
            else:
                lr = group["adam_lr"]
                b1, b2 = group["adam_betas"]
                eps = group["adam_eps"]
                wd = group["adam_wd"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    st["step"] += 1
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)
        return loss


def build_normuon_optimizer(
    model: nn.Module,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-3,
    wd: float = 1e-4,
    ns_steps: int = 5,
    max_aspect_scale: float = 2.0,
) -> NorMuonAdamW:
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_emb_or_head = (
            "emb" in lname or "lm_head" in lname or "head" in lname
            or "router" in lname
            or lname.endswith("fc2.weight") or lname.endswith("fc_out.weight")
        )
        if p.ndim >= 2 and not is_emb_or_head and p.size(0) >= 8 and p.size(1) >= 8:
            muon_params.append(p)
        else:
            adam_params.append(p)
    groups = []
    if muon_params:
        groups.append({"params": muon_params, "use_muon": True})
    if adam_params:
        groups.append({"params": adam_params, "use_muon": False})
    return NorMuonAdamW(
        groups,
        muon_lr=muon_lr,
        muon_wd=wd,
        ns_steps=ns_steps,
        max_aspect_scale=max_aspect_scale,
        adam_lr=adam_lr,
        adam_wd=wd,
    )
