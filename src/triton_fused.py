"""
Fused GPU Execution Primitives for NWL-1 1.0
============================================
1) `batched_normuon_directions`: Groups all 2D matrices of identical shape (R, C)
   (e.g. MoE experts, repeated Transformer projections, LoRA A/B adapters) into
   single `[B, R, C]` tensors and runs Polar Express via batched `torch.bmm` in
   FP16/BF16 — saturating GPU Tensor Cores instead of launching 100-250 serial GEMMs.
2) `triton_fused_micro_update`: Custom `@triton.jit` kernel fusing feature construction
   (`asinh`, `log10`, `tanh`), FiLM-modulated `Micro-MLP (8 -> 12 -> 12 -> 1, SiLU)`,
   weight update `w += dw`, and curvature/velocity updates (`accel`, `dw_ema`, `v_slow`,
   `prev_dw`) into ONE single HBM pass!
   Includes automatic PyTorch fallback on CPU so all unit tests run anywhere.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.spectral import POLAR_EXPRESS_COEFFS

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


# ==============================================================================
# 1. Batched Polar-Express NorMuon (`torch.bmm` over same-shape 2D matrices!)
# ==============================================================================

@torch.no_grad()
def batched_polar_express(G_batch: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    G_batch: [B, R, C] tensor of same-shape 2D matrices.
    Runs Polar Express minimax 5-step polar decomposition in ONE batched `torch.bmm` stream!
    """
    dtype = torch.bfloat16 if (G_batch.is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    if not G_batch.is_cuda:
        dtype = torch.float32
    X = G_batch.to(dtype)
    transposed = False
    if X.size(1) > X.size(2):
        X = X.transpose(1, 2).contiguous()
        transposed = True
    # Per-matrix Frobenius norm: [B, 1, 1]
    norms = torch.linalg.vector_norm(X.reshape(X.size(0), -1), dim=1).view(-1, 1, 1)
    X = X / (norms * 1.01 + 1e-7)
    n_iter = min(steps, len(POLAR_EXPRESS_COEFFS))
    for i in range(n_iter):
        a, b, c = POLAR_EXPRESS_COEFFS[i]
        A = torch.bmm(X, X.transpose(1, 2))
        B_mat = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B_mat, X)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X.float()


@torch.no_grad()
def batched_normuon_directions(
    g_2d_list: List[Optional[torch.Tensor]],
    row_var_list: List[Optional[torch.Tensor]],
    beta2: float = 0.95,
    steps: int = 5,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    """
    Groups all non-None 2D gradients by `(R, C)` shape and computes Polar-Express
    NorMuon directions in batched `torch.bmm` calls!
    """
    n = len(g_2d_list)
    u_out: List[Optional[torch.Tensor]] = [None] * n
    rv_out: List[Optional[torch.Tensor]] = list(row_var_list)

    groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, g in enumerate(g_2d_list):
        if g is not None:
            groups[(g.size(0), g.size(1))].append(idx)

    for shape, idxs in groups.items():
        G_b = torch.stack([g_2d_list[i] for i in idxs], dim=0)  # [B, R, C]
        U_b = batched_polar_express(G_b, steps=steps)           # [B, R, C] fp32
        row_sq = (U_b * U_b).mean(dim=2, keepdim=True)          # [B, R, 1]

        if all(row_var_list[i] is not None for i in idxs):
            V_prev = torch.stack([row_var_list[i] for i in idxs], dim=0)
            V_b = V_prev.mul(beta2).add_(row_sq, alpha=1.0 - beta2)
        else:
            V_b = row_sq

        U_norm = U_b * torch.rsqrt(V_b.clamp_min(1e-10))
        orig_rms = torch.sqrt((U_b * U_b).mean(dim=(1, 2), keepdim=True) + 1e-12)
        new_rms = torch.sqrt((U_norm * U_norm).mean(dim=(1, 2), keepdim=True) + 1e-12)
        U_norm = U_norm * (orig_rms / new_rms.clamp_min(1e-8))

        for k, orig_idx in enumerate(idxs):
            u_out[orig_idx] = U_norm[k]
            rv_out[orig_idx] = V_b[k]

    return u_out, rv_out


# ==============================================================================
# 2. Custom `@triton.jit` Fused Micro-MLP + Weight & Velocity Update Kernel!
# ==============================================================================

if HAS_TRITON:
    @triton.jit
    def _triton_nwl1_micro_update_kernel(
        w_ptr, g_ptr, m1_ptr, m2_ptr, rms_ptr, u_ptr, base_ptr, adam_ptr,
        prev_dw_ptr, dw_ema_ptr, v_slow_ptr, accel_ptr,
        fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr, out_w_ptr, out_b_ptr,
        gamma_ptr, beta_ptr,
        g_base_ptr, g_wd_ptr, step_mult_ptr, base_lr_ptr, shape_scale_ptr,
        inv_g_ptr, w_rms_ptr,
        N,
        HAS_PREV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        # Load per-tensor scalars once
        inv_g = tl.load(inv_g_ptr)
        w_rms = tl.load(w_rms_ptr)
        g_base = tl.load(g_base_ptr)
        g_wd = tl.load(g_wd_ptr)
        step_mult = tl.load(step_mult_ptr)
        base_lr = tl.load(base_lr_ptr)
        shape_scale = tl.load(shape_scale_ptr)
        out_b = tl.load(out_b_ptr)

        # Load parameter vectors (1 coalesced HBM read!)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(m1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(m2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rms = tl.load(rms_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u_f = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        base_dir = tl.load(base_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        adam_dir = tl.load(adam_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Feature construction in registers (exact asinh, log10, tanh!)
        gs = g * inv_g
        m1s = m1 * inv_g
        m2s = m2 * inv_g
        f0 = tl.log(gs + tl.sqrt(gs * gs + 1.0))
        f1 = tl.log(m1s + tl.sqrt(m1s * m1s + 1.0))
        f2 = tl.log(m2s + tl.sqrt(m2s * m2s + 1.0))
        f3 = tl.minimum(tl.maximum(tl.log(rms * inv_g + 1e-4) * (0.4342944819 / 3.0), -2.0), 2.0)
        f4 = adam_dir
        f5 = tl.minimum(tl.maximum(w / (w_rms + 1e-6), -5.0), 5.0)
        # tanh(5 * gs) = (e^(10*gs) - 1) / (e^(10*gs) + 1) clamped for stability
        t_in = tl.minimum(tl.maximum(gs * 5.0, -10.0), 10.0)
        e2 = tl.exp(2.0 * t_in)
        f6 = (e2 - 1.0) / (e2 + 1.0)
        f7 = u_f

        # Layer 1: h1[j] = silu((sum_i W1[j,i]*f_i + b1[j]) * gamma[j] + beta[j]) for j in 0..11
        # Unrolled in registers via small loop over hidden=12!
        corr = tl.full((BLOCK,), out_b, dtype=tl.float32)
        # Store h1 in a small 2D tile [BLOCK, 12] via tl.dot? Even simpler: pack f into [BLOCK, 8]
        # and use tl.dot with padded 16-wide tile? Wait: 12 scalar register vars is zero-overhead!
        h1_0 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_1 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_2 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_3 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_4 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_5 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_6 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_7 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_8 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_9 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_10 = tl.zeros((BLOCK,), dtype=tl.float32)
        h1_11 = tl.zeros((BLOCK,), dtype=tl.float32)

        for j in tl.static_range(12):
            base_j = j * 8
            acc = tl.load(fc1_b_ptr + j)
            acc += tl.load(fc1_w_ptr + base_j + 0) * f0
            acc += tl.load(fc1_w_ptr + base_j + 1) * f1
            acc += tl.load(fc1_w_ptr + base_j + 2) * f2
            acc += tl.load(fc1_w_ptr + base_j + 3) * f3
            acc += tl.load(fc1_w_ptr + base_j + 4) * f4
            acc += tl.load(fc1_w_ptr + base_j + 5) * f5
            acc += tl.load(fc1_w_ptr + base_j + 6) * f6
            acc += tl.load(fc1_w_ptr + base_j + 7) * f7
            acc = acc * tl.load(gamma_ptr + j) + tl.load(beta_ptr + j)
            val = acc * tl.sigmoid(acc)
            if j == 0: h1_0 = val
            if j == 1: h1_1 = val
            if j == 2: h1_2 = val
            if j == 3: h1_3 = val
            if j == 4: h1_4 = val
            if j == 5: h1_5 = val
            if j == 6: h1_6 = val
            if j == 7: h1_7 = val
            if j == 8: h1_8 = val
            if j == 9: h1_9 = val
            if j == 10: h1_10 = val
            if j == 11: h1_11 = val

        # Layer 2 + Residual + Output dot in registers!
        for k in tl.static_range(12):
            base_k = k * 12
            acc2 = tl.load(fc2_b_ptr + k)
            acc2 += tl.load(fc2_w_ptr + base_k + 0) * h1_0
            acc2 += tl.load(fc2_w_ptr + base_k + 1) * h1_1
            acc2 += tl.load(fc2_w_ptr + base_k + 2) * h1_2
            acc2 += tl.load(fc2_w_ptr + base_k + 3) * h1_3
            acc2 += tl.load(fc2_w_ptr + base_k + 4) * h1_4
            acc2 += tl.load(fc2_w_ptr + base_k + 5) * h1_5
            acc2 += tl.load(fc2_w_ptr + base_k + 6) * h1_6
            acc2 += tl.load(fc2_w_ptr + base_k + 7) * h1_7
            acc2 += tl.load(fc2_w_ptr + base_k + 8) * h1_8
            acc2 += tl.load(fc2_w_ptr + base_k + 9) * h1_9
            acc2 += tl.load(fc2_w_ptr + base_k + 10) * h1_10
            acc2 += tl.load(fc2_w_ptr + base_k + 11) * h1_11
            res = h1_0 if k == 0 else (h1_1 if k == 1 else (h1_2 if k == 2 else (h1_3 if k == 3 else (
                  h1_4 if k == 4 else (h1_5 if k == 5 else (h1_6 if k == 6 else (h1_7 if k == 7 else (
                  h1_8 if k == 8 else (h1_9 if k == 9 else (h1_10 if k == 10 else h1_11))))))))))
            z = acc2 + res
            h2_k = z * tl.sigmoid(z)
            corr += tl.load(out_w_ptr + k) * h2_k

        # Final weight delta + weight decay + NaN/Inf guard
        dw = -base_lr * shape_scale * step_mult * (g_base * base_dir + 0.25 * corr) - g_wd * base_lr * w
        dw = tl.where(dw == dw, dw, 0.0)
        dw = tl.minimum(tl.maximum(dw, -1e4), 1e4)

        # Store updated weight + velocity states in ONE fused HBM write pass!
        tl.store(w_ptr + offs, w + dw, mask=mask)
        if HAS_PREV:
            pdw = tl.load(prev_dw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dema = tl.load(dw_ema_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            vs = tl.load(v_slow_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(accel_ptr + offs, dw - pdw, mask=mask)
            tl.store(dw_ema_ptr + offs, 0.85 * dema + 0.15 * dw, mask=mask)
            tl.store(v_slow_ptr + offs, 0.94 * vs + 0.06 * dw, mask=mask)
        else:
            tl.store(accel_ptr + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=mask)
            tl.store(dw_ema_ptr + offs, dw, mask=mask)
            tl.store(v_slow_ptr + offs, dw, mask=mask)
        tl.store(prev_dw_ptr + offs, dw, mask=mask)


@torch.no_grad()
def triton_fused_micro_and_state_update(
    w_flat: torch.Tensor,
    g_flat: torch.Tensor,
    m1_f: torch.Tensor,
    m2_f: torch.Tensor,
    rms_f: torch.Tensor,
    u_feat: torch.Tensor,
    base_dir: torch.Tensor,
    adam_dir: torch.Tensor,
    prev_dw: torch.Tensor,
    dw_ema: torch.Tensor,
    v_slow: torch.Tensor,
    accel: torch.Tensor,
    fc1_w: torch.Tensor, fc1_b: torch.Tensor,
    fc2_w: torch.Tensor, fc2_b: torch.Tensor,
    out_w: torch.Tensor, out_b: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor,
    g_base: torch.Tensor, g_wd: torch.Tensor, step_mult: torch.Tensor,
    base_lr: torch.Tensor, shape_scale: torch.Tensor,
    inv_g: torch.Tensor, w_rms: torch.Tensor,
    has_prev: bool,
) -> bool:
    """
    Launch fused Triton kernel when CUDA+Triton+FP32 contiguous are available.
    Returns True if Triton ran in-place, False if caller should use PyTorch fallback.
    """
    if not (HAS_TRITON and w_flat.is_cuda and w_flat.dtype == torch.float32 and w_flat.is_contiguous()):
        return False
    N = w_flat.numel()
    BLOCK = 1024
    grid = ((N + BLOCK - 1) // BLOCK,)
    _triton_nwl1_micro_update_kernel[grid](
        w_flat, g_flat.contiguous(), m1_f.contiguous(), m2_f.contiguous(),
        rms_f.contiguous(), u_feat.contiguous(), base_dir.contiguous(), adam_dir.contiguous(),
        prev_dw, dw_ema, v_slow, accel,
        fc1_w.contiguous(), fc1_b.contiguous(), fc2_w.contiguous(), fc2_b.contiguous(),
        out_w.reshape(-1).contiguous(), out_b.reshape(-1).contiguous(),
        gamma.contiguous(), beta.contiguous(),
        g_base, g_wd, step_mult, base_lr, shape_scale,
        inv_g, w_rms,
        N,
        HAS_PREV=has_prev,
        BLOCK=BLOCK,
    )
    return True
