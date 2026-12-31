"""
R5 Fused GPU Execution Kernel for the first prototype 1.0 (`nwl/triton_fused.py`)
===================================================================
The **R5** Triton engine executes the first prototype at near-hardware roofline speed on GPU:
  1) `triton_flat_pass1_moments_stats` (1 global launch across ALL tensors):
     - updates FP16 quantized `m1, m2` and FP32 `v` in-place via zero-copy flat buffers
     - computes per-tensor stats (`w_sq`, `g_sq`, `m1_bc_sq`, `g_max`, `gz_count`)
     - packs Nesterov `g_nes` directly into pre-allocated BMM group buffers (zero stack!)
  2) `batched_normuon_group_inplace` (zero-stack in-place `torch.baddbmm` Polar Express):
     - uses native FP16 Tensor Cores on Turing/Volta (SM 7.x) and BF16 on Ampere+ (SM 8.0+)
     - writes normalized directions directly into static `_bmm_u_ptrs`
  3) `triton_flat_pass2_micro_update` (1 global launch across ALL tensors):
     - register-tuned `BLOCK=256 / num_warps=4` (zero register spilling)
     - features + FiLM Micro-MLP (`8->12->12->1`, SiLU) + FP32 weight update + FP16 velocity states
     - exact cosine & RMS dot-products accumulated in registers via `tl.atomic_add`
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch

from nwl.spectral import POLAR_EXPRESS_COEFFS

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
    # Native BF16 Tensor Cores require Ampere+ (SM 8.0+); Turing/Volta (SM 7.x, e.g. T4) emulate BF16 ~5x slower!
    if G_batch.is_cuda:
        has_native_bf16 = torch.cuda.get_device_capability(G_batch.device)[0] >= 8
        dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    else:
        dtype = torch.float32
    X = G_batch.to(dtype)
    transposed = False
    if X.size(1) > X.size(2):
        X = X.transpose(1, 2).contiguous()
        transposed = True
    # Avoid allocating a full FP32 copy of X; guard FP16 overflow (+inf * 0 = NaN) on zero-grad matrices
    norms = torch.linalg.vector_norm(X.reshape(X.size(0), -1), dim=1, dtype=torch.float32).view(-1, 1, 1)
    inv_n = torch.where(norms > 1e-12, 1.0 / (norms * 1.01 + 1e-6), torch.zeros_like(norms))
    if dtype == torch.float16:
        X = (X.float() * inv_n).to(dtype)
    else:
        X = X * inv_n.to(dtype)
    n_iter = min(steps, len(POLAR_EXPRESS_COEFFS))
    A = torch.empty((X.size(0), X.size(1), X.size(1)), dtype=dtype, device=X.device)
    B_mat = torch.empty_like(A)
    X_next = torch.empty_like(X)
    for i in range(n_iter):
        a, b, c = POLAR_EXPRESS_COEFFS[i]
        torch.bmm(X, X.transpose(1, 2), out=A)
        torch.baddbmm(A, A, A, beta=b, alpha=c, out=B_mat)
        torch.baddbmm(X, B_mat, X, beta=a, alpha=1.0, out=X_next)
        X, X_next = X_next, X
    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X


@torch.no_grad()
def batched_normuon_group_inplace(
    G_b: torch.Tensor,
    V_b: torch.Tensor,
    U_out: torch.Tensor,
    beta2: float = 0.95,
    steps: int = 5,
    has_row_v: bool = True,
) -> torch.Tensor:
    """
    Zero-stack in-place Batched Polar-Express NorMuon for ONE pre-packed shape group `(B, r, c)`.
    Writes normalized direction directly into pre-allocated `U_out` (so static `_u_ptrs` stay valid!)
    and updates persistent `V_b` in-place. Returns 1-D `inv_u` `[B]` in FP32.
    """
    U_b = batched_polar_express(G_b, steps=steps)
    u_dtype = U_b.dtype
    row_sq = (U_b * U_b).mean(dim=2, keepdim=True, dtype=torch.float32)
    if has_row_v:
        V_b.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
    else:
        V_b.copy_(row_sq)
    step_scale = torch.where(V_b > 1e-12, torch.rsqrt(V_b.clamp_min(1e-10)), torch.zeros_like(V_b))
    if u_dtype == torch.float16:
        U_out.copy_((U_b.float() * step_scale).to(u_dtype))
    else:
        torch.mul(U_b, step_scale.to(u_dtype), out=U_out)
    orig_rms = torch.sqrt(row_sq.mean(dim=1, keepdim=True) + 1e-12)
    new_rms = torch.sqrt((U_out * U_out).mean(dim=(1, 2), keepdim=True, dtype=torch.float32) + 1e-12)
    rms_ratio = torch.where(orig_rms > 1e-10, orig_rms / new_rms.clamp_min(1e-8), torch.zeros_like(orig_rms)).clamp(0.0, 1e3)
    U_out.mul_(rms_ratio.to(u_dtype))
    inv_u = torch.where(orig_rms > 1e-10, 1.0 / orig_rms.clamp_min(1e-6), torch.zeros_like(orig_rms)).view(-1)
    return torch.nan_to_num(inv_u, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def batched_normuon_directions(
    g_2d_list: List[Optional[torch.Tensor]],
    row_var_list: List[Optional[torch.Tensor]],
    beta2: float = 0.95,
    steps: int = 5,
    precomputed_groups: Optional[List[List[int]]] = None,
    return_inv_rms: bool = False,
):
    n = len(g_2d_list)
    u_out: List[Optional[torch.Tensor]] = [None] * n
    rv_out: List[Optional[torch.Tensor]] = list(row_var_list)
    inv_rms_out: List[Optional[torch.Tensor]] = [None] * n

    if precomputed_groups is not None:
        group_lists = [
            [i for i in grp if g_2d_list[i] is not None]
            for grp in precomputed_groups
        ]
    else:
        groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, g in enumerate(g_2d_list):
            if g is not None:
                groups[(g.size(0), g.size(1))].append(idx)
        group_lists = list(groups.values())

    for idxs in group_lists:
        if not idxs:
            continue
        G_b = torch.stack([g_2d_list[i] for i in idxs], dim=0)
        U_b = batched_polar_express(G_b, steps=steps)  # FP16/BF16 on CUDA, FP32 on CPU
        u_dtype = U_b.dtype
        row_sq = (U_b * U_b).mean(dim=2, keepdim=True, dtype=torch.float32)

        if all(row_var_list[i] is not None for i in idxs):
            V_prev = torch.stack([row_var_list[i] for i in idxs], dim=0)
            V_b = V_prev.mul(beta2).add_(row_sq, alpha=1.0 - beta2)
        else:
            V_b = row_sq

        step_scale = torch.rsqrt(V_b.clamp_min(1e-10)).to(u_dtype)
        U_norm = U_b * step_scale
        orig_rms = torch.sqrt(row_sq.mean(dim=1, keepdim=True) + 1e-12)
        new_rms = torch.sqrt((U_norm * U_norm).mean(dim=(1, 2), keepdim=True, dtype=torch.float32) + 1e-12)
        U_norm = U_norm * (orig_rms / new_rms.clamp_min(1e-8)).to(u_dtype)
        inv_u_b = (1.0 / orig_rms.clamp_min(1e-6)).view(-1)

        for k, orig_idx in enumerate(idxs):
            u_out[orig_idx] = U_norm[k]
            rv_out[orig_idx] = V_b[k]
            inv_rms_out[orig_idx] = inv_u_b[k]

    if return_inv_rms:
        return u_out, rv_out, inv_rms_out
    return u_out, rv_out


# ==============================================================================
# 2. Custom `@triton.jit` Pass-1 (Moments + Stats) & Pass-2 (Micro-MLP + Cosine)
# ==============================================================================

if HAS_TRITON:
    @triton.jit
    def _triton_pass1_moments_stats_kernel(
        w_ptr, g_ptr, m1_ptr, m2_ptr, v_ptr,
        stats_ptr,  # [5]: [w_sq, g_sq, m1_bc_sq, g_max, gz_count]
        b1, b2, inv_bc1,
        N,
        STATE_FP16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(m1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(m2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m1 = m1 * b1 + g * (1.0 - b1)
        m2 = m2 * 0.95 + g * 0.05
        v = v * b2 + g * g * (1.0 - b2)

        if STATE_FP16:
            tl.store(m1_ptr + offs, m1.to(tl.float16), mask=mask)
            tl.store(m2_ptr + offs, m2.to(tl.float16), mask=mask)
        else:
            tl.store(m1_ptr + offs, m1, mask=mask)
            tl.store(m2_ptr + offs, m2, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

        m1_bc = m1 * inv_bc1
        abs_g = tl.abs(g)
        gz = tl.where(mask & (abs_g <= 1e-12), 1.0, 0.0)

        tl.atomic_add(stats_ptr + 0, tl.sum(w * w, axis=0))
        tl.atomic_add(stats_ptr + 1, tl.sum(g * g, axis=0))
        tl.atomic_add(stats_ptr + 2, tl.sum(m1_bc * m1_bc, axis=0))
        tl.atomic_max(stats_ptr + 3, tl.max(tl.where(mask, abs_g, 0.0), axis=0))
        tl.atomic_add(stats_ptr + 4, tl.sum(gz, axis=0))


    @triton.jit
    def _triton_pass2_micro_and_cosine_kernel(
        w_ptr, g_ptr, m1_ptr, m2_ptr, v_ptr, u_ptr,
        prev_dw_ptr, dw_ema_ptr, v_slow_ptr, accel_ptr,
        cos_stats_ptr,  # [5]: [dw_sq, dot_prev, prev_sq, dot_ema, ema_sq]
        fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr, out_w_ptr, out_b_ptr,
        gamma_ptr, beta_ptr,
        g_base_ptr, g_wd_ptr, step_mult_ptr, base_lr_ptr, shape_scale_ptr,
        inv_g_ptr, w_rms_ptr, inv_u_rms_ptr,
        inv_bc1, inv_bc2, inv_bcv,
        N,
        USE_SPECTRAL: tl.constexpr,
        HAS_PREV: tl.constexpr,
        STATE_FP16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        inv_g = tl.load(inv_g_ptr)
        w_rms = tl.load(w_rms_ptr)
        g_base = tl.load(g_base_ptr)
        g_wd = tl.load(g_wd_ptr)
        step_mult = tl.load(step_mult_ptr)
        base_lr = tl.load(base_lr_ptr)
        shape_scale = tl.load(shape_scale_ptr)
        out_b = tl.load(out_b_ptr)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(m1_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_bc1
        m2 = tl.load(m2_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_bc2
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_bcv
        rms = tl.sqrt(v + 1e-12)
        adam_dir = tl.minimum(tl.maximum(m1 / (rms + 1e-6), -5.0), 5.0)

        if USE_SPECTRAL:
            inv_u = tl.load(inv_u_rms_ptr)
            u_raw = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            u_f = tl.minimum(tl.maximum(u_raw * inv_u, -5.0), 5.0)
            base_dir = u_raw
        else:
            u_f = adam_dir
            base_dir = adam_dir

        # Features in registers (zero temp tensors!)
        gs = g * inv_g
        m1s = m1 * inv_g
        m2s = m2 * inv_g
        f0 = tl.log(gs + tl.sqrt(gs * gs + 1.0))
        f1 = tl.log(m1s + tl.sqrt(m1s * m1s + 1.0))
        f2 = tl.log(m2s + tl.sqrt(m2s * m2s + 1.0))
        f3 = tl.minimum(tl.maximum(tl.log(rms * inv_g + 1e-4) * (0.4342944819 / 3.0), -2.0), 2.0)
        f4 = adam_dir
        f5 = tl.minimum(tl.maximum(w / (w_rms + 1e-6), -5.0), 5.0)
        t_in = tl.minimum(tl.maximum(gs * 5.0, -10.0), 10.0)
        e2 = tl.exp(2.0 * t_in)
        f6 = (e2 - 1.0) / (e2 + 1.0)
        f7 = u_f

        corr = tl.full((BLOCK,), out_b, dtype=tl.float32)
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
            corr += tl.load(out_w_ptr + k) * (z * tl.sigmoid(z))

        dw = -base_lr * shape_scale * step_mult * (g_base * base_dir + 0.25 * corr) - g_wd * base_lr * w
        dw = tl.where(mask & (dw == dw), dw, 0.0)
        dw = tl.minimum(tl.maximum(dw, -1e4), 1e4)

        tl.store(w_ptr + offs, w + dw, mask=mask)
        tl.atomic_add(cos_stats_ptr + 0, tl.sum(dw * dw, axis=0))

        if HAS_PREV:
            pdw = tl.load(prev_dw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dema = tl.load(dw_ema_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            vs = tl.load(v_slow_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.atomic_add(cos_stats_ptr + 1, tl.sum(dw * pdw, axis=0))
            tl.atomic_add(cos_stats_ptr + 2, tl.sum(pdw * pdw, axis=0))
            tl.atomic_add(cos_stats_ptr + 3, tl.sum(dw * dema, axis=0))
            tl.atomic_add(cos_stats_ptr + 4, tl.sum(dema * dema, axis=0))
            new_acc = dw - pdw
            new_dema = 0.85 * dema + 0.15 * dw
            new_vs = 0.94 * vs + 0.06 * dw
        else:
            new_acc = tl.zeros((BLOCK,), dtype=tl.float32)
            new_dema = dw
            new_vs = dw

        if STATE_FP16:
            tl.store(accel_ptr + offs, new_acc.to(tl.float16), mask=mask)
            tl.store(dw_ema_ptr + offs, new_dema.to(tl.float16), mask=mask)
            tl.store(v_slow_ptr + offs, new_vs.to(tl.float16), mask=mask)
            tl.store(prev_dw_ptr + offs, dw.to(tl.float16), mask=mask)
        else:
            tl.store(accel_ptr + offs, new_acc, mask=mask)
            tl.store(dw_ema_ptr + offs, new_dema, mask=mask)
            tl.store(v_slow_ptr + offs, new_vs, mask=mask)
            tl.store(prev_dw_ptr + offs, dw, mask=mask)


@torch.no_grad()
def triton_fused_pass1_moments_stats(
    w_flat: torch.Tensor,
    g_flat: torch.Tensor,
    m1_flat: torch.Tensor,
    m2_flat: torch.Tensor,
    v_flat: torch.Tensor,
    stats_out: torch.Tensor,  # [5] zero-initialized fp32 GPU tensor
    b1: float, b2: float, inv_bc1: float,
) -> bool:
    if not (HAS_TRITON and w_flat.is_cuda and w_flat.is_contiguous()):
        return False
    N = w_flat.numel()
    state_fp16 = (m1_flat.dtype == torch.float16)
    BLOCK = 1024 if N >= 65536 else 512
    num_warps = 4
    grid = ((N + BLOCK - 1) // BLOCK,)
    _triton_pass1_moments_stats_kernel[grid](
        w_flat, g_flat.contiguous(), m1_flat, m2_flat, v_flat,
        stats_out, b1, b2, inv_bc1, N, STATE_FP16=state_fp16, BLOCK=BLOCK, num_warps=num_warps,
    )
    return True


@torch.no_grad()
def triton_fused_pass2_micro_update(
    w_flat: torch.Tensor,
    g_flat: torch.Tensor,
    m1_flat: torch.Tensor,
    m2_flat: torch.Tensor,
    v_flat: torch.Tensor,
    u_flat: Optional[torch.Tensor],
    prev_dw: torch.Tensor,
    dw_ema: torch.Tensor,
    v_slow: torch.Tensor,
    accel: torch.Tensor,
    cos_stats_out: torch.Tensor,  # [5] zero-initialized fp32 GPU tensor
    fc1_w: torch.Tensor, fc1_b: torch.Tensor,
    fc2_w: torch.Tensor, fc2_b: torch.Tensor,
    out_w: torch.Tensor, out_b: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor,
    g_base: torch.Tensor, g_wd: torch.Tensor, step_mult: torch.Tensor,
    base_lr: torch.Tensor, shape_scale: torch.Tensor,
    inv_g: torch.Tensor, w_rms: torch.Tensor, inv_u_rms: torch.Tensor,
    inv_bc1: float, inv_bc2: float, inv_bcv: float,
    use_spectral: bool, has_prev: bool,
) -> bool:
    if not (HAS_TRITON and w_flat.is_cuda and w_flat.dtype == torch.float32 and w_flat.is_contiguous()):
        return False
    N = w_flat.numel()
    state_fp16 = (prev_dw.dtype == torch.float16)
    # Tuned on Tesla T4: B=256/W=4 eliminates register spilling (5.87 ms FP16 vs 22.2 ms at B=2048!)
    if state_fp16:
        BLOCK = 256
        num_warps = 4
    else:
        BLOCK = 512
        num_warps = 8
    grid = ((N + BLOCK - 1) // BLOCK,)
    u_arg = u_flat.contiguous() if (use_spectral and u_flat is not None) else w_flat
    _triton_pass2_micro_and_cosine_kernel[grid](
        w_flat, g_flat.contiguous(), m1_flat, m2_flat, v_flat, u_arg,
        prev_dw, dw_ema, v_slow, accel, cos_stats_out,
        fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
        gamma, beta,
        g_base, g_wd, step_mult, base_lr, shape_scale,
        inv_g, w_rms, inv_u_rms,
        inv_bc1, inv_bc2, inv_bcv,
        N, USE_SPECTRAL=use_spectral, HAS_PREV=has_prev, STATE_FP16=state_fp16,
        BLOCK=BLOCK, num_warps=num_warps,
    )
    return True


# ==============================================================================
# 3. Round 4: Single-Launch Multi-Tensor Flat-Buffer Triton Kernels!
#    Replaces 180-252 per-tensor kernel launches with ONE global Pass-1 launch
#    and ONE global Pass-2 launch (2.41x faster on SparseMoE, ~2.4e-7 parity!).
# ==============================================================================

def build_flat_block_map(
    params: List[torch.Tensor],
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Precompute static (tid, local_offset, flat_offset) per Triton program block."""
    tids, locs, flts, numels = [], [], [], []
    flt_off = 0
    for tid, p in enumerate(params):
        n = p.numel()
        numels.append(n)
        n_blk = (n + block_size - 1) // block_size
        for b in range(n_blk):
            tids.append(tid)
            locs.append(b * block_size)
            flts.append(flt_off + b * block_size)
        flt_off += n
    return (
        torch.tensor(tids, dtype=torch.int32, device=device),
        torch.tensor(locs, dtype=torch.int32, device=device),
        torch.tensor(flts, dtype=torch.int64, device=device),
        torch.tensor(numels, dtype=torch.int32, device=device),
        flt_off,
    )


if HAS_TRITON:
    @triton.jit
    def _triton_flat_pass1_kernel(
        block_tid_ptr, block_loc_ptr, block_flt_ptr, tensor_n_ptr,
        w_ptrs_ptr, g_ptrs_ptr, bmm_out_ptrs_ptr,
        flat_m1_ptr, flat_m2_ptr, flat_v_ptr,
        stats_ptr,       # [n_t, 5] fp32
        inv_bc1_ptr,     # [n_t] fp32
        inv_bc2_ptr,     # [n_t] fp32
        b1, b2,
        STATE_FP16: tl.constexpr,
        U_FP16: tl.constexpr,
        W_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        bid = tl.program_id(0)
        tid = tl.load(block_tid_ptr + bid)
        g_addr = tl.load(g_ptrs_ptr + tid)
        if g_addr == 0:
            return

        loc = tl.load(block_loc_ptr + bid)
        flt = tl.load(block_flt_ptr + bid)
        N_t = tl.load(tensor_n_ptr + tid)
        w_addr = tl.load(w_ptrs_ptr + tid)
        inv_bc1 = tl.load(inv_bc1_ptr + tid)

        if W_BF16:
            w_base = w_addr.to(tl.pointer_type(tl.bfloat16))
        else:
            w_base = w_addr.to(tl.pointer_type(tl.float32))
        g_base = g_addr.to(tl.pointer_type(tl.float32))

        ar = tl.arange(0, BLOCK)
        loc_offs = loc + ar
        flt_offs = flt + ar
        mask = loc_offs < N_t

        w = tl.load(w_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(flat_m1_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(flat_m2_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(flat_v_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32)

        m1 = m1 * b1 + g * (1.0 - b1)
        m2 = m2 * 0.95 + g * 0.05
        v = v * b2 + g * g * (1.0 - b2)

        if STATE_FP16:
            tl.store(flat_m1_ptr + flt_offs, m1.to(tl.float16), mask=mask)
            tl.store(flat_m2_ptr + flt_offs, m2.to(tl.float16), mask=mask)
        else:
            tl.store(flat_m1_ptr + flt_offs, m1, mask=mask)
            tl.store(flat_m2_ptr + flt_offs, m2, mask=mask)
        tl.store(flat_v_ptr + flt_offs, v, mask=mask)

        # Round 5: Write Nesterov g_nes directly into pre-packed BMM group buffer (ZERO extra launches/stack!)
        bmm_addr = tl.load(bmm_out_ptrs_ptr + tid)
        if bmm_addr != 0:
            inv_bc2 = tl.load(inv_bc2_ptr + tid)
            g_nes = g + m2 * (0.95 * inv_bc2)
            if U_FP16:
                bmm_base = bmm_addr.to(tl.pointer_type(tl.float16))
                tl.store(bmm_base + loc_offs, g_nes.to(tl.float16), mask=mask)
            else:
                bmm_base = bmm_addr.to(tl.pointer_type(tl.bfloat16))
                tl.store(bmm_base + loc_offs, g_nes.to(tl.bfloat16), mask=mask)

        m1_bc = m1 * inv_bc1
        abs_g = tl.abs(g)
        gz = tl.where(mask & (abs_g <= 1e-12), 1.0, 0.0)

        s_base = stats_ptr + tid * 5
        tl.atomic_add(s_base + 0, tl.sum(w * w, axis=0))
        tl.atomic_add(s_base + 1, tl.sum(g * g, axis=0))
        tl.atomic_add(s_base + 2, tl.sum(m1_bc * m1_bc, axis=0))
        tl.atomic_max(s_base + 3, tl.max(tl.where(mask, abs_g, 0.0), axis=0))
        tl.atomic_add(s_base + 4, tl.sum(gz, axis=0))


    @triton.jit
    def _triton_flat_pass2_kernel(
        block_tid_ptr, block_loc_ptr, block_flt_ptr, tensor_n_ptr,
        w_ptrs_ptr, g_ptrs_ptr, u_ptrs_ptr,
        flat_m1_ptr, flat_m2_ptr, flat_v_ptr,
        flat_pdw_ptr, flat_dema_ptr, flat_vs_ptr, flat_acc_ptr,
        cos_stats_ptr,   # [n_t, 5] fp32
        fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr, out_w_ptr, out_b_ptr,
        gamma_all_ptr, beta_all_ptr,     # [n_t, 12]
        g_base_all_ptr, g_wd_all_ptr, step_mult_all_ptr,
        lr_2d_ptr, lr_1d_ptr, shape_scales_ptr,
        inv_g_all_ptr, w_rms_all_ptr, inv_u_all_ptr,
        inv_bc1_ptr, inv_bc2_ptr, inv_bcv_ptr,
        HAS_PREV: tl.constexpr,
        STATE_FP16: tl.constexpr,
        U_FP16: tl.constexpr,
        W_BF16: tl.constexpr,
        ENABLE_LEAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        bid = tl.program_id(0)
        tid = tl.load(block_tid_ptr + bid)
        g_addr = tl.load(g_ptrs_ptr + tid)
        if g_addr == 0:
            return

        loc = tl.load(block_loc_ptr + bid)
        flt = tl.load(block_flt_ptr + bid)
        N_t = tl.load(tensor_n_ptr + tid)
        w_addr = tl.load(w_ptrs_ptr + tid)
        u_addr = tl.load(u_ptrs_ptr + tid)

        if W_BF16:
            w_base = w_addr.to(tl.pointer_type(tl.bfloat16))
        else:
            w_base = w_addr.to(tl.pointer_type(tl.float32))
        g_base = g_addr.to(tl.pointer_type(tl.float32))

        ar = tl.arange(0, BLOCK)
        loc_offs = loc + ar
        flt_offs = flt + ar
        mask = loc_offs < N_t

        inv_g = tl.load(inv_g_all_ptr + tid)
        w_rms = tl.load(w_rms_all_ptr + tid)
        g_b = tl.load(g_base_all_ptr + tid)
        g_wd = tl.load(g_wd_all_ptr + tid)
        step_mult = tl.load(step_mult_all_ptr + tid)
        shape_scale = tl.load(shape_scales_ptr + tid)
        inv_bc1 = tl.load(inv_bc1_ptr + tid)
        inv_bc2 = tl.load(inv_bc2_ptr + tid)
        inv_bcv = tl.load(inv_bcv_ptr + tid)
        out_b = tl.load(out_b_ptr)

        w = tl.load(w_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(flat_m1_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bc1
        m2 = tl.load(flat_m2_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bc2
        v = tl.load(flat_v_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bcv
        rms = tl.sqrt(v + 1e-12)
        adam_dir = tl.minimum(tl.maximum(m1 / (rms + 1e-6), -5.0), 5.0)

        if u_addr != 0:
            inv_u = tl.load(inv_u_all_ptr + tid)
            if U_FP16:
                u_base = u_addr.to(tl.pointer_type(tl.float16))
            else:
                u_base = u_addr.to(tl.pointer_type(tl.bfloat16))
            u_raw = tl.load(u_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
            u_f = tl.minimum(tl.maximum(u_raw * inv_u, -5.0), 5.0)
            base_dir = u_raw
            base_lr = tl.load(lr_2d_ptr)
        else:
            u_f = adam_dir
            base_dir = adam_dir
            base_lr = tl.load(lr_1d_ptr)

        gs = g * inv_g
        m1s = m1 * inv_g
        m2s = m2 * inv_g
        f0 = tl.log(gs + tl.sqrt(gs * gs + 1.0))
        f1 = tl.log(m1s + tl.sqrt(m1s * m1s + 1.0))
        f2 = tl.log(m2s + tl.sqrt(m2s * m2s + 1.0))
        f3 = tl.minimum(tl.maximum(tl.log(rms * inv_g + 1e-4) * (0.4342944819 / 3.0), -2.0), 2.0)
        f4 = adam_dir
        f5 = tl.minimum(tl.maximum(w / (w_rms + 1e-6), -5.0), 5.0)
        t_in = tl.minimum(tl.maximum(gs * 5.0, -10.0), 10.0)
        e2 = tl.exp(2.0 * t_in)
        f6 = (e2 - 1.0) / (e2 + 1.0)
        f7 = u_f

        gamma_ptr = gamma_all_ptr + tid * 12
        beta_ptr = beta_all_ptr + tid * 12

        corr = tl.full((BLOCK,), out_b, dtype=tl.float32)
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
            corr += tl.load(out_w_ptr + k) * (z * tl.sigmoid(z))

        dw = -base_lr * shape_scale * step_mult * (g_b * base_dir + 0.25 * corr) - g_wd * base_lr * w
        dw = tl.where(mask & (dw == dw), dw, 0.0)
        dw = tl.minimum(tl.maximum(dw, -1e4), 1e4)

        if W_BF16:
            tl.store(w_base + loc_offs, (w + dw).to(tl.bfloat16), mask=mask)
        else:
            tl.store(w_base + loc_offs, w + dw, mask=mask)
        c_base = cos_stats_ptr + tid * 5
        tl.atomic_add(c_base + 0, tl.sum(dw * dw, axis=0))

        if HAS_PREV:
            pdw = tl.load(flat_pdw_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32)
            dema = tl.load(flat_dema_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32)
            tl.atomic_add(c_base + 1, tl.sum(dw * pdw, axis=0))
            tl.atomic_add(c_base + 2, tl.sum(pdw * pdw, axis=0))
            tl.atomic_add(c_base + 3, tl.sum(dw * dema, axis=0))
            tl.atomic_add(c_base + 4, tl.sum(dema * dema, axis=0))
            new_dema = 0.85 * dema + 0.15 * dw
            if ENABLE_LEAP:
                vs = tl.load(flat_vs_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32)
                new_acc = dw - pdw
                new_vs = 0.94 * vs + 0.06 * dw
        else:
            new_dema = dw
            if ENABLE_LEAP:
                new_acc = tl.zeros((BLOCK,), dtype=tl.float32)
                new_vs = dw

        if STATE_FP16:
            tl.store(flat_dema_ptr + flt_offs, new_dema.to(tl.float16), mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw.to(tl.float16), mask=mask)
            if ENABLE_LEAP:
                tl.store(flat_acc_ptr + flt_offs, new_acc.to(tl.float16), mask=mask)
                tl.store(flat_vs_ptr + flt_offs, new_vs.to(tl.float16), mask=mask)
        else:
            tl.store(flat_dema_ptr + flt_offs, new_dema, mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw, mask=mask)
            if ENABLE_LEAP:
                tl.store(flat_acc_ptr + flt_offs, new_acc, mask=mask)
                tl.store(flat_vs_ptr + flt_offs, new_vs, mask=mask)


@torch.no_grad()
def triton_flat_pass1_moments_stats(
    b1_tid: torch.Tensor, b1_loc: torch.Tensor, b1_flt: torch.Tensor, t_numels: torch.Tensor,
    w_ptrs: torch.Tensor, g_ptrs: torch.Tensor, bmm_out_ptrs: torch.Tensor,
    flat_m1: torch.Tensor, flat_m2: torch.Tensor, flat_v: torch.Tensor,
    stats_out: torch.Tensor, inv_bc1_t: torch.Tensor, inv_bc2_t: torch.Tensor,
    b1: float, b2: float, u_fp16: bool = True, w_bf16: bool = False,
) -> bool:
    if not (HAS_TRITON and flat_m1.is_cuda):
        return False
    state_fp16 = (flat_m1.dtype == torch.float16)
    _triton_flat_pass1_kernel[(b1_tid.numel(),)](
        b1_tid, b1_loc, b1_flt, t_numels, w_ptrs, g_ptrs, bmm_out_ptrs,
        flat_m1, flat_m2, flat_v, stats_out, inv_bc1_t, inv_bc2_t,
        b1, b2, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16, BLOCK=1024, num_warps=4,
    )
    return True


@torch.no_grad()
def triton_flat_pass2_micro_update(
    b2_tid: torch.Tensor, b2_loc: torch.Tensor, b2_flt: torch.Tensor, t_numels: torch.Tensor,
    w_ptrs: torch.Tensor, g_ptrs: torch.Tensor, u_ptrs: torch.Tensor,
    flat_m1: torch.Tensor, flat_m2: torch.Tensor, flat_v: torch.Tensor,
    flat_pdw: torch.Tensor, flat_dema: torch.Tensor, flat_vs: Optional[torch.Tensor], flat_acc: Optional[torch.Tensor],
    cos_stats_out: torch.Tensor,
    fc1_w: torch.Tensor, fc1_b: torch.Tensor,
    fc2_w: torch.Tensor, fc2_b: torch.Tensor,
    out_w: torch.Tensor, out_b: torch.Tensor,
    gamma_all: torch.Tensor, beta_all: torch.Tensor,
    g_base_all: torch.Tensor, g_wd_all: torch.Tensor, step_mult_all: torch.Tensor,
    lr_2d: torch.Tensor, lr_1d: torch.Tensor, shape_scales: torch.Tensor,
    inv_g_all: torch.Tensor, w_rms_all: torch.Tensor, inv_u_all: torch.Tensor,
    inv_bc1_t: torch.Tensor, inv_bc2_t: torch.Tensor, inv_bcv_t: torch.Tensor,
    has_prev: bool, u_fp16: bool, w_bf16: bool = False, enable_leap: bool = True,
) -> bool:
    if not (HAS_TRITON and flat_m1.is_cuda):
        return False
    state_fp16 = (flat_pdw.dtype == torch.float16)
    blk = 256 if state_fp16 else 512
    warps = 4 if state_fp16 else 8
    vs_arg = flat_vs if (enable_leap and flat_vs is not None) else flat_pdw
    acc_arg = flat_acc if (enable_leap and flat_acc is not None) else flat_pdw
    _triton_flat_pass2_kernel[(b2_tid.numel(),)](
        b2_tid, b2_loc, b2_flt, t_numels, w_ptrs, g_ptrs, u_ptrs,
        flat_m1, flat_m2, flat_v, flat_pdw, flat_dema, vs_arg, acc_arg,
        cos_stats_out,
        fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
        gamma_all, beta_all, g_base_all, g_wd_all, step_mult_all,
        lr_2d, lr_1d, shape_scales, inv_g_all, w_rms_all, inv_u_all,
        inv_bc1_t, inv_bc2_t, inv_bcv_t,
        HAS_PREV=has_prev, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16,
        ENABLE_LEAP=enable_leap, BLOCK=blk, num_warps=warps,
    )
    return True
