"""
Muon (MomentUm Orthogonalized by Newton-Schulz) + Hybrid MuonAdamW Optimizer.
Applies Newton-Schulz polar orthogonalization to 2D+ hidden weight matrices and
standard AdamW to 1D parameters, norms, embeddings, and output heads.
"""

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Quintic Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    Coefficients from Keller Jordan's Muon implementation.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    if not G.is_cuda:
        dtype = torch.float32
    X = G.to(dtype)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """
    Hybrid Muon + AdamW optimizer:
      - Parameters marked `use_muon=True` (2D+ hidden linear/conv weights) use Muon
        with Nesterov momentum + Newton-Schulz orthogonalization + aspect-ratio scaling.
      - Parameters marked `use_muon=False` (biases, norms, embeddings, final head) use AdamW.
    """
    def __init__(
        self,
        param_groups,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_wd: float = 1e-4,
        ns_steps: int = 5,
        adam_lr: float = 3e-3,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        adam_wd: float = 1e-4,
        max_aspect_scale: float = 2.0,
    ):
        defaults = dict(
            muon_lr=muon_lr,
            muon_momentum=muon_momentum,
            muon_wd=muon_wd,
            ns_steps=ns_steps,
            adam_lr=adam_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            adam_wd=adam_wd,
            max_aspect_scale=max_aspect_scale,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def damp_momentum(self, factor: float = 0.85):
        """Gently damp momentum buffers after an accepted weight leap to avoid overshoot."""
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                if "momentum_buffer" in st:
                    st["momentum_buffer"].mul_(factor)
                if "exp_avg" in st:
                    st["exp_avg"].mul_(factor)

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
                wd = group["muon_wd"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    # Nesterov lookahead
                    g_nes = g.add(buf, alpha=beta)

                    orig_shape = g_nes.shape
                    if g_nes.ndim > 2:
                        # Conv2d [out, in, kh, kw] -> [out, in*kh*kw]
                        g_2d = g_nes.view(orig_shape[0], -1)
                    else:
                        g_2d = g_nes

                    u = zeropower_via_newtonschulz5(g_2d, steps=ns_steps)
                    # Safe aspect-ratio RMS scaling: clamp for thin matrices (e.g. LoRA 3072x16)
                    raw_scale = max(1.0, g_2d.size(0) / g_2d.size(1)) ** 0.5
                    max_scale = group.get("max_aspect_scale", 2.0)
                    scale = min(raw_scale, max_scale) if max_scale is not None else raw_scale
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u.view(orig_shape), alpha=-lr * scale)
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


def build_muon_optimizer(
    model: nn.Module,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-3,
    wd: float = 1e-4,
    muon_momentum: float = 0.95,
) -> MuonAdamW:
    """
    Partition parameters cleanly:
      - Muon: 2D/4D hidden weights (excluding embeddings, output heads, and 1D params)
      - AdamW: embeddings, final classification/LM head, biases, and norms
    """
    muon_params = []
    adam_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_emb_or_head = (
            "emb" in lname
            or "lm_head" in lname
            or "head" in lname
            or name.endswith("fc2.weight")
            or name.endswith("fc_out.weight")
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

    return MuonAdamW(
        groups,
        muon_lr=muon_lr,
        muon_momentum=muon_momentum,
        muon_wd=wd,
        adam_lr=adam_lr,
        adam_wd=wd,
    )
