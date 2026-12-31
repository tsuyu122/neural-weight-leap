"""
Custom fused GPU kernel for NWL (`nwl/kernel/`)
============================================================
Extends R5.1 with zero extra kernel launches:
  1) `batched_normuon_group_inplace_custom`:
     - Zero-stack in-place `torch.baddbmm` Polar Express (native BF16 on SM 8.0+, FP16 on SM 7.x)
     - Extracts `spec_cond` (log1p(||A0||_F / trace(A0)) proxy of inverse sqrt effective rank)
       directly from the step-0 Gram matrix `A0 = X0 @ X0^T` at ~zero cost!
  2) `custom_flat_pass1`:
     - Single global launch: updates FP16 `m1, m2` and FP32 `v`, packs Nesterov `g_nes`,
       and outputs 6 stats per tensor (`w_sq, g_sq, m1_bc_sq, g_max, gz_count, cautious_count`).
  3) `custom_flat_pass2`:
     - Single global launch: FiLM Micro-MLP (`8->12->12->1`), optional **per-layer soft
       Cautious gate** (`where(g * m1 > 0, 1.0, 1.0 - c_gate)`), weight update, FP16 states,
       and exact cosine/RMS dot-products via `tl.atomic_add`.

The `@triton.jit` kernels live in `kernels.py`; this module holds the host-side code and the
`KERNEL_*` runtime switches.

kernel-opt (measured on Tesla T4, see results/nwl/kernel_runtime_results.json):
  - Pass-2 `cw` kernel: Micro-MLP weights passed as 277 scalar kernel args (constant bank) instead
    of ~300 per-thread scalar loads; BLOCK 512 / 4 warps. Bit-identical dW to the original kernel.
  - Polar Express: tall matrices iterate in Gram form with transposed views (no copies); fused
    normalisation; skinny (min dim <= 32, e.g. LoRA) groups use a Triton split-K Gram + fused
    `aX + XB` step that also accumulates the next Gram (1 read + 1 write of X per step).
  - NorMuon: row scale and RMS restore folded into one FP32 per-row factor, single output pass.
  - Tried and dropped: `tl.dot` (FP16 tensor-core) Micro-MLP Pass-2 -> slower on SM 7.5
    (shared-memory layout conversions), and atomic-based skinny Gram (contention).
"""

from typing import Optional, Tuple

import torch

from nwl.spectral import POLAR_EXPRESS_COEFFS
from nwl.triton_fused import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    from nwl.kernel.kernels import (
        _ck_bscale_kernel,
        _ck_normuon_tail_kernel,
        _ck_skinny_gram_kernel,
        _ck_skinny_step_kernel,
        _custom_flat_pass1_kernel,
        _custom_flat_pass2_cw_kernel,
        _custom_flat_pass2_cwh_kernel,
        _custom_flat_pass2_kernel,
    )
else:
    triton = None
    tl = None


def _ck_bscale(X0: torch.Tensor, inv_n: torch.Tensor, out: torch.Tensor) -> None:
    Bn = X0.size(0)
    N = X0[0].numel()
    if (KERNEL_FAST_BSCALE and HAS_TRITON and X0.is_cuda and X0.is_contiguous() and out.is_contiguous()
            and X0.dtype in (torch.float16, torch.bfloat16) and out.dtype == X0.dtype):
        blk = 2048
        _ck_bscale_kernel[(Bn, triton.cdiv(N, blk))](X0, out, inv_n.reshape(-1).contiguous(), N, BLOCK=blk, num_warps=4)
    else:
        torch.mul(X0, inv_n, out=out)


KERNEL_FAST_BSCALE = True
KERNEL_FUSED_TAIL = True         # NorMuon tail (V, row scale, inv_u, spec scatter) in one Triton kernel
KERNEL_SKINNY_MAX_M = 32       # Triton skinny Polar-Express path for min(r, c) <= this
KERNEL_SKINNY_MIN_K = 512       # ... and max(r, c) >= this (cuBLAS is fine below)
KERNEL_SKINNY_CK = 64
KERNEL_SKINNY_TARGET_PROGS = 320  # ~8 CTAs per T4 SM
KERNEL_SKINNY_NW_WIDE = 2
KERNEL_SKINNY_CK_TALL = 64
KERNEL_SKINNY_NW_TALL = 2
KERNEL_SKINNY_TP_WIDE = 320
KERNEL_SKINNY_TP_TALL = 320
KERNEL_SKINNY_GRAM_STEP_WIDE = True
KERNEL_SKINNY_GRAM_STEP_TALL = False
KERNEL_SKINNY_ROWSQ = True       # NorMuon row stats from the last skinny PE step (no torch row-norm pass)


def _ck_skinny_ok(G: torch.Tensor) -> bool:
    if not (HAS_TRITON and G.is_cuda and G.dim() == 3 and G.is_contiguous()):
        return False
    m, K = min(G.size(1), G.size(2)), max(G.size(1), G.size(2))
    return m <= KERNEL_SKINNY_MAX_M and K >= KERNEL_SKINNY_MIN_K


@torch.no_grad()
def _ck_skinny_polar_express(G_batch: torch.Tensor, steps: int, dtype: torch.dtype,
                             inplace: bool = False, row_sq_out: Optional[torch.Tensor] = None
                             ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Polar Express for skinny matrices (LoRA A/B: 16 x 2048 .. 11008 x 16). Same iteration and
    rounding points as the cuBLAS path, but the Gram (r x r, r <= 32) is accumulated in FP32
    instead of being rounded to FP16 first (slightly MORE accurate).
    `inplace=True` iterates directly inside `G_batch` (each program loads a tile before storing the
    same tile, so in-place is race-free) -> zero full-size temporaries."""
    Bn, r, c = G_batch.shape
    tall = r > c
    m, K = (c, r) if tall else (r, c)
    MP = 16 if m <= 16 else 32
    # Measured on T4: CK >= 256 tiles degrade ~10x (spills); tall prefers 64/2w, wide 128/4w
    if tall or MP > 16:
        CK, nw, tp = KERNEL_SKINNY_CK_TALL, KERNEL_SKINNY_NW_TALL, KERNEL_SKINNY_TP_TALL
    else:
        CK, nw, tp = KERNEL_SKINNY_CK, KERNEL_SKINNY_NW_WIDE, KERNEL_SKINNY_TP_WIDE
    total_tiles = triton.cdiv(K, CK)
    S = max(1, min(total_tiles, triton.cdiv(tp, Bn)))
    n_tiles = triton.cdiv(total_tiles, S)
    S = triton.cdiv(total_tiles, n_tiles)
    if tall:
        sb, sk, sm = r * c, c, 1
    else:
        sb, sk, sm = r * c, 1, c
    dev = G_batch.device
    Xin = G_batch if G_batch.dtype == dtype else G_batch.to(dtype)

    P = torch.empty((Bn, S, MP, MP), dtype=torch.float32, device=dev)
    step_gram = inplace and (Xin is G_batch) and (KERNEL_SKINNY_GRAM_STEP_TALL if tall else KERNEL_SKINNY_GRAM_STEP_WIDE)
    if step_gram:
        # Gram of the raw input via the step kernel with a=1, B=0 (Y == T exactly, written back in
        # place): its in-register Gram path is 2-3x faster on SM75 than tl.trans of a loaded tile.
        Z = torch.zeros((Bn, MP, MP), dtype=dtype, device=dev)
        one = torch.ones(Bn, dtype=torch.float32, device=dev)
        _ck_skinny_step_kernel[(Bn, S)](
            Xin, Xin, Z, P, one, 1.0, K, m, sb, sk, sm, n_tiles, S,
            MP=MP, CK=CK, IN_SCALE=False, GRAM=True, rowsq_ptr=P, inv_rowlen=1.0, ROWSQ=0, num_warps=nw,
        )
    else:
        _ck_skinny_gram_kernel[(Bn, S)](Xin, P, K, m, sb, sk, sm, n_tiles, S, MP=MP, CK=CK, num_warps=nw)
    A = P.sum(dim=1) if S > 1 else P[:, 0].clone()
    tr_raw = A.diagonal(dim1=1, dim2=2).sum(dim=1)                 # == ||G||_F^2
    norms = tr_raw.clamp_min(0.0).sqrt().view(-1, 1, 1)
    # Guard against FP16 overflow (+inf * 0 = NaN) when a matrix has zero gradient (e.g., LoRA A at step 1)
    inv_n = torch.where(norms > 1e-12, 1.0 / (norms * 1.01 + 1e-6), torch.zeros_like(norms))
    A.mul_(inv_n * inv_n)
    frob = torch.linalg.vector_norm(A.reshape(Bn, -1), dim=1)
    tr = A.diagonal(dim1=1, dim2=2).sum(dim=1)
    spec_cond = torch.where(tr > 1e-6, frob / tr.clamp_min(1e-6), torch.zeros_like(tr)).clamp(0.0, 1.0)

    n_iter = min(steps, len(POLAR_EXPRESS_COEFFS))
    scale = inv_n.reshape(-1).contiguous()
    inplace = inplace and (Xin is G_batch)
    if n_iter == 0:
        X = Xin if inplace else torch.empty(G_batch.shape, dtype=dtype, device=dev)
        torch.mul(Xin, inv_n, out=X)
        return X, spec_cond
    if inplace:
        bufs = [Xin, Xin]
    else:
        bufs = [torch.empty(G_batch.shape, dtype=dtype, device=dev), torch.empty(G_batch.shape, dtype=dtype, device=dev)]
    cur = Xin
    # kernel-opt: the NorMuon row statistic mean_j(U_ij^2) is produced by the LAST step kernel from the
    # rounded tile in registers (saves a torch reduction over a 16-wide inner dim, ~1 ms on Qwen-LoRA)
    rs_mode = 0
    if row_sq_out is not None:
        rs_mode = 1 if tall else 2
        rs_buf = row_sq_out if tall else torch.empty((Bn, S, MP), dtype=torch.float32, device=dev)
    for i in range(n_iter):
        a, b, cc = POLAR_EXPRESS_COEFFS[i]
        Bm = torch.baddbmm(A, A, A, beta=b, alpha=cc).to(dtype).contiguous()
        gram = i < n_iter - 1
        out = bufs[i % 2]
        last_rs = rs_mode if i == n_iter - 1 else 0
        _ck_skinny_step_kernel[(Bn, S)](
            cur, out, Bm, P, scale, float(a), K, m, sb, sk, sm, n_tiles, S,
            MP=MP, CK=CK, IN_SCALE=(i == 0), GRAM=gram,
            rowsq_ptr=(rs_buf if last_rs else P), inv_rowlen=1.0 / float(c), ROWSQ=last_rs, num_warps=nw,
        )
        cur = out
        if gram:
            A = P.sum(dim=1) if S > 1 else P[:, 0].clone()
    if rs_mode == 2:
        row_sq_out.copy_(rs_buf.sum(dim=1)[:, :m].view(row_sq_out.shape))
    return cur, spec_cond


@torch.no_grad()
def batched_polar_express_with_cond(G_batch: torch.Tensor, steps: int = 5,
                                    inplace: bool = False, row_sq_out: Optional[torch.Tensor] = None
                                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched in-place `torch.baddbmm` Polar Express returning `(U_b, spec_cond [B])`.

    kernel-opt: tall matrices (r > c) are iterated in their Gram form `A = X^T X`, `X' = aX + X B`
    with transposed *views* (cuBLAS transpose flags) instead of two `.transpose().contiguous()`
    copies; normalisation is a single fused `mul(out=)` (FP32 math, one rounding) instead of
    `X.float() * inv_n -> .to(fp16)` (two full-size temporaries). The input is never modified
    unless `inplace=True` (then `G_batch` is used as one of the two ping-pong work buffers and
    the result may alias it; numerically identical).
    """
    if G_batch.is_cuda:
        has_native_bf16 = torch.cuda.get_device_capability(G_batch.device)[0] >= 8
        dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    else:
        dtype = torch.float32

    if KERNEL_SKINNY_MAX_M > 0 and dtype != torch.float32 and _ck_skinny_ok(G_batch):
        return _ck_skinny_polar_express(G_batch, steps, dtype, inplace=inplace, row_sq_out=row_sq_out)

    B = G_batch.size(0)
    X0 = G_batch if G_batch.dtype == dtype else G_batch.to(dtype)
    # square: X p(X^T X) == p(X X^T) X, and the X^T X (TN) GEMM is ~30% faster on SM75
    tall = X0.size(1) > X0.size(2) or (KERNEL_PE_FOLD_A and X0.size(1) == X0.size(2))
    m = min(X0.size(1), X0.size(2))

    norms = torch.linalg.vector_norm(X0.reshape(B, -1), dim=1, dtype=torch.float32).view(-1, 1, 1)
    # Guard against FP16 overflow (+inf * 0 = NaN) when a matrix has zero gradient (e.g., LoRA A at step 1)
    inv_n = torch.where(norms > 1e-12, 1.0 / (norms * 1.01 + 1e-6), torch.zeros_like(norms))
    n_iter = min(steps, len(POLAR_EXPRESS_COEFFS))
    x_next0 = None
    if inplace and X0 is G_batch and X0.is_contiguous():
        if n_iter % 2 == 1:
            # odd #steps: start in a temp so the final iterate lands back in G_batch
            X = torch.empty(X0.shape, dtype=dtype, device=X0.device)
            x_next0 = G_batch
        else:
            X = X0                               # elementwise in-place normalisation (same rounding)
    else:
        X = torch.empty(X0.shape, dtype=dtype, device=X0.device)
    if dtype == torch.float16:
        _ck_bscale(X0, inv_n, X)             # FP32 math, single FP16 rounding (== (X.float()*inv_n).to(fp16))
    else:
        torch.mul(X0, inv_n.to(dtype), out=X)

    A = torch.empty((B, m, m), dtype=dtype, device=X.device)
    B_mat = torch.empty_like(A)
    X_next = x_next0 if x_next0 is not None else torch.empty_like(X)
    spec_cond = torch.zeros(B, dtype=torch.float32, device=X.device)

    for i in range(n_iter):
        a, b, c = POLAR_EXPRESS_COEFFS[i]
        if tall:
            torch.bmm(X.transpose(1, 2), X, out=A)       # A = X^T X  (== X'X'^T of the transposed form)
        else:
            torch.bmm(X, X.transpose(1, 2), out=A)
        if i == 0:
            # Free spectral conditioning proxy from step-0 Gram matrix A = X0 @ X0^T
            # ||A||_F / trace(A) lies in [1/sqrt(r), 1]; higher = lower effective rank / worse conditioning
            frob = torch.linalg.vector_norm(A.reshape(B, -1), dim=1, dtype=torch.float32)
            tr = A.diagonal(dim1=1, dim2=2).sum(dim=1, dtype=torch.float32)
            spec_cond = torch.where(tr > 1e-6, frob / tr.clamp_min(1e-6), torch.zeros_like(tr)).clamp(0.0, 1.0)
        torch.baddbmm(A, A, A, beta=b, alpha=c, out=B_mat)
        if KERNEL_PE_FOLD_A:
            # X' = aX + XB = X (B + aI): plain bmm is ~40% faster than baddbmm(beta!=0) on SM75
            B_mat.diagonal(dim1=1, dim2=2).add_(a)
            if tall:
                torch.bmm(X, B_mat, out=X_next)
            else:
                torch.bmm(B_mat, X, out=X_next)
        elif tall:
            torch.baddbmm(X, X, B_mat, beta=a, alpha=1.0, out=X_next)   # (B X^T)^T = X B  (B symmetric)
        else:
            torch.baddbmm(X, B_mat, X, beta=a, alpha=1.0, out=X_next)
        X, X_next = X_next, X

    return X, torch.nan_to_num(spec_cond, nan=0.0, posinf=1.0, neginf=0.0)


@torch.no_grad()
def batched_normuon_group_inplace_custom(
    G_b: torch.Tensor,
    V_b: torch.Tensor,
    U_out: torch.Tensor,
    beta2: float = 0.95,
    steps: int = 5,
    has_row_v: bool = True,
    inplace_g: bool = False,
    row_scale_out: Optional[torch.Tensor] = None,
    scatter_out: Optional[tuple] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-stack in-place NorMuon returning `(inv_u [B], spec_cond [B])`.

    `scatter_out=(tids [B] int64, inv_u_all, spec_all_or_None)` (needs `row_scale_out`, CUDA): the
    whole tail runs in ONE Triton kernel that writes inv_u / spec_cond straight into the runtime's
    per-tensor arrays at `tids`; the function then returns `(None, None)`.

    `row_scale_out` [B, r] FP32: if given, the per-row factor is written there and U_out receives the
    UNSCALED Polar-Express output (the custom kernel Pass-2 applies the factor in FP32, ROW_SCALE path).

    kernel-opt: the row-variance scale and the RMS-restoring ratio are folded into ONE per-row FP32
    factor and applied with a single `mul(out=U_out)`. `mean(U_out^2)` is obtained analytically
    as `mean_i(row_sq_i * s_i^2)` (no extra pass over U, no FP16 `U*U` temporaries). This is
    also safer: the combined factor is formed in FP32 before touching FP16, so a huge
    `rsqrt(V)` can no longer overflow U_out to +inf before the ratio pulls it back.
    """
    # `inplace_g=True`: Polar Express may use G_b as work memory (contents destroyed) and U_out may
    # be G_b itself (the custom kernel runtime does this to drop the separate U buffers).
    fused_rs = (KERNEL_SKINNY_ROWSQ and G_b.is_cuda and KERNEL_SKINNY_MAX_M > 0 and _ck_skinny_ok(G_b)
                and steps > 0)
    row_sq = torch.empty((G_b.size(0), G_b.size(1), 1), dtype=torch.float32, device=G_b.device) if fused_rs else None
    U_b, spec_cond = batched_polar_express_with_cond(G_b, steps=steps, inplace=inplace_g, row_sq_out=row_sq)
    u_dtype = U_b.dtype
    n_cols = U_b.size(2)
    if not fused_rs:
        row_sq = torch.linalg.vector_norm(U_b, dim=2, keepdim=True, dtype=torch.float32).square_().div_(n_cols)
    if (scatter_out is not None and row_scale_out is not None and KERNEL_FUSED_TAIL and HAS_TRITON and G_b.is_cuda
            and V_b.is_contiguous() and row_scale_out.is_contiguous() and V_b.dtype == torch.float32):
        if U_b.data_ptr() != U_out.data_ptr():
            U_out.copy_(U_b)
        tids, inv_u_all, spec_all = scatter_out
        Bn, R = G_b.size(0), G_b.size(1)
        _ck_normuon_tail_kernel[(Bn,)](
            row_sq.contiguous(), V_b, row_scale_out, inv_u_all,
            spec_all if spec_all is not None else inv_u_all, spec_cond.contiguous(), tids,
            R, float(beta2), HAS_V=bool(has_row_v), WRITE_SPEC=spec_all is not None,
            BLOCK_R=min(1024, triton.next_power_of_2(R)), num_warps=4,
        )
        return None, None
    if has_row_v:
        V_b.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
    else:
        V_b.copy_(row_sq)
    # Guard against rsqrt(1e-10)=1e5 overflowing FP16 (+inf * 0 = NaN) on zero-grad rows/matrices
    step_scale = torch.where(V_b > 1e-12, torch.rsqrt(V_b.clamp_min(1e-10)), torch.zeros_like(V_b))
    orig_rms = torch.sqrt(row_sq.mean(dim=1, keepdim=True) + 1e-12)
    new_rms = torch.sqrt((row_sq * step_scale * step_scale).mean(dim=1, keepdim=True) + 1e-12)
    rms_ratio = torch.where(orig_rms > 1e-10, orig_rms / new_rms.clamp_min(1e-8), torch.zeros_like(orig_rms)).clamp(0.0, 1e3)
    scale = step_scale * rms_ratio
    if row_scale_out is not None:
        row_scale_out.copy_(scale.view(row_scale_out.shape))
        if U_b.data_ptr() != U_out.data_ptr():
            U_out.copy_(U_b)
    elif u_dtype == torch.float16 or u_dtype == torch.bfloat16:
        torch.mul(U_b, scale, out=U_out)     # FP32 math, single rounding into U_out
    else:
        torch.mul(U_b, scale.to(u_dtype), out=U_out)
    inv_u = torch.where(orig_rms > 1e-10, 1.0 / orig_rms.clamp_min(1e-6), torch.zeros_like(orig_rms)).view(-1)
    return torch.nan_to_num(inv_u, nan=0.0, posinf=0.0, neginf=0.0), spec_cond


# ------------------------------------------------------------------------------
# Pass-2 configuration (kernel-opt). `KERNEL_P2_BLOCK` is the block size the runtime builds its
# Pass-2 block map with; `custom_flat_pass2(..., block_size=KERNEL_P2_BLOCK)` must be given
# the same value. Calls WITHOUT `block_size` keep the legacy custom kernel contract (256 FP16 / 512 FP32
# map + original scalar kernel), so external callers are unaffected.
# ------------------------------------------------------------------------------
KERNEL_P2_IMPL = "cwfast"       # "cwfast" (default: cw + HW tanh.approx/lg2.approx, dW rel ~3e-5) | "cw" (bit-exact) | "scalar" (original)
# "cwh" (opt-in): Micro-MLP in packed half2 (HFMA2), ~12% faster Pass-2 on T4 but FP16 cancellation in the
# output layer can reach ~2e-1 relative dW on tensors whose correction terms cancel -> NOT a default.
KERNEL_P2_BLOCK = 512
KERNEL_P2_WARPS = 4
_ck_wcache = {}

# ------------------------------------------------------------------------------
# kernel-opt round 2: runtime switches read by `FastLiveNWLOptimizer` (nwl/core/optimizer.py).
#   KERNEL_P1_BLOCK / KERNEL_P1_WARPS : Pass-1 block map + launch config (read at optimizer init).
#   KERNEL_U_IN_G    : NorMuon writes U into the G staging buffer (no separate U buffers, -2 B per
#                  2D param of VRAM); Polar Express then iterates in place (read at init).
#   KERNEL_NO_SYNC   : no host sync per step. The only device->host value the step needed was the
#                  global ||dW|| / ||W|| ratio of one loss-tracker feature; it is now computed on
#                  the GPU and written into the feature vector (same formula, FP32).
#   KERNEL_CUDA_GRAPH: capture Pass-1 + Polar Express + stats + controller + Pass-2 + post-stats
#                  in one CUDA graph once the step is in steady state (needs KERNEL_NO_SYNC); any
#                  change of shapes / flags / Micro-MLP weights / editor storage re-captures,
#                  steps with missing 2D grads run eagerly. Read every step.
#   KERNEL_PE_STREAMS: >1 runs the Polar-Express groups round-robin on that many CUDA streams.
# ------------------------------------------------------------------------------
KERNEL_P1_BLOCK = 1024
KERNEL_P1_WARPS = 4
KERNEL_U_IN_G = True
KERNEL_PE_FOLD_A = True          # cuBLAS PE: X' = X (B + aI) via bmm; square matrices in X^T X form
KERNEL_ROW_SCALE_P2 = True       # NorMuon row scale applied in Pass-2 (needs KERNEL_U_IN_G; read at init)
KERNEL_NO_SYNC = True
KERNEL_CUDA_GRAPH = True
KERNEL_PE_STREAMS = 1
KERNEL_GRAPH_MAX_CAPTURES = 4
KERNEL_COMPILE_CTRL = False      # torch.compile the features + controller block (opt-in; first steps compile)


def ck_pass2_legacy_block(state_fp16: bool) -> int:
    return 256 if state_fp16 else 512


def _ck_micro_weight_args(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b):
    """The 277 Micro-MLP scalars in `_custom_flat_pass2_cw_kernel` argument order. Cached on
    (storage pointer, version counter): the D2H `.tolist()` only happens when the editor weights
    were actually modified (never during inference; once per meta-update during training)."""
    ts = (fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
    key = tuple((t.data_ptr(), t._version, tuple(t.shape)) for t in ts)
    v_map = _ck_wcache.setdefault("v_map", {})
    hit = v_map.get(key)
    if hit is not None:
        return hit
    assert tuple(fc1_w.shape) == (12, 8) and tuple(fc2_w.shape) == (12, 12), "cw Pass-2 is generated for 8->12->12->1"
    flat = torch.cat([t.detach().float().reshape(-1) for t in ts]).tolist()
    if len(v_map) >= 16:
        v_map.pop(next(iter(v_map)))
    v_map[key] = flat
    return flat


def _ck_pack_h2(x: torch.Tensor) -> torch.Tensor:
    """FP32 tensor -> int32 tensor holding the FP16 value twice ((h << 16) | h), on device."""
    h = x.to(torch.float16).view(torch.int16).to(torch.int32) & 0xFFFF
    return h | (h << 16)


def _ck_micro_weight_args_h(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b):
    """`cwh` argument list: the 276 MLP weights/biases as packed half2 int32 ((h << 16) | h, signed)
    followed by `out_b` as FP32. Derived from (and cached with) the cw list -> no extra D2H copy."""
    import numpy as np
    flat = _ck_micro_weight_args(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
    h_map = _ck_wcache.setdefault("h_map", {})
    fkey = id(flat)
    hit = h_map.get(fkey)
    if hit is not None and hit[0] is flat:
        return hit[1]
    u = np.asarray(flat[:-1], dtype=np.float32).astype(np.float16).view(np.uint16).astype(np.uint32)
    pk = ((u << 16) | u).astype(np.uint32).view(np.int32).tolist()
    args = pk + [flat[-1]]
    if len(h_map) >= 16:
        h_map.pop(next(iter(h_map)))
    h_map[fkey] = (flat, args)
    return args


@torch.no_grad()
def custom_flat_pass1(
    b1_tid, b1_loc, b1_flt, t_numels,
    w_ptrs, g_ptrs, bmm_out_ptrs,
    flat_m1, flat_m2, flat_v,
    stats_out, inv_bc1_t, inv_bc2_t,
    b1: float, b2: float, u_fp16: bool = True, w_bf16: bool = False,
    block_size: Optional[int] = None, num_warps: Optional[int] = None,
) -> bool:
    """`block_size` MUST equal the block size the `b1_*` map was built with (default 1024)."""
    if not (HAS_TRITON and flat_m1.is_cuda):
        return False
    state_fp16 = (flat_m1.dtype == torch.float16)
    blk = int(block_size) if block_size is not None else 1024
    warps = int(num_warps) if num_warps is not None else (KERNEL_P1_WARPS if block_size is not None else 4)
    _custom_flat_pass1_kernel[(b1_tid.numel(),)](
        b1_tid, b1_loc, b1_flt, t_numels, w_ptrs, g_ptrs, bmm_out_ptrs,
        flat_m1, flat_m2, flat_v, stats_out, inv_bc1_t, inv_bc2_t,
        b1, b2, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16, BLOCK=blk, num_warps=warps,
    )
    return True


@torch.no_grad()
def custom_flat_pass2(
    b2_tid, b2_loc, b2_flt, t_numels,
    w_ptrs, g_ptrs, u_ptrs,
    flat_m1, flat_m2, flat_v, flat_pdw, flat_dema,
    cos_stats_out,
    fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
    gamma_all, beta_all,
    g_base_all, g_wd_all, step_mult_all, c_gate_all,
    lr_2d, lr_1d, shape_scales,
    inv_g_all, w_rms_all, inv_u_all,
    inv_bc1_t, inv_bc2_t, inv_bcv_t,
    has_prev: bool, u_fp16: bool, w_bf16: bool = False, use_cautious: bool = True,
    scale_corr: bool = False,
    block_size: Optional[int] = None, impl: Optional[str] = None, num_warps: Optional[int] = None,
    row_scale_ptrs: Optional[torch.Tensor] = None, row_ncols: Optional[torch.Tensor] = None,
) -> bool:
    """`block_size` MUST equal the block size the `b2_*` map was built with. When omitted the
    legacy custom kernel contract applies (256 FP16 / 512 FP32 map, original scalar kernel).
    `row_scale_ptrs` [n_t] int64 (0 = none) + `row_ncols` [n_t] int32: per-tensor FP32 NorMuon row
    scales applied to U inside the kernel (U then holds the raw Polar-Express output)."""
    if not (HAS_TRITON and flat_m1.is_cuda):
        return False
    state_fp16 = (flat_pdw.dtype == torch.float16)
    row_scale = row_scale_ptrs is not None
    rs_p = row_scale_ptrs if row_scale else u_ptrs
    rs_n = row_ncols if row_scale else t_numels
    if block_size is None:
        blk = ck_pass2_legacy_block(state_fp16)
        warps = num_warps or (4 if state_fp16 else 8)
        impl = impl or "scalar"
    else:
        blk = int(block_size)
        warps = num_warps or KERNEL_P2_WARPS
        impl = impl or KERNEL_P2_IMPL
    if impl == "cwh" and not scale_corr:
        impl = "cwfast"   # legacy corr feeds the whole FP16 MLP sum into dW (~3e-3): keep FP32 there
    if impl == "cwh" and tuple(fc1_w.shape) == (12, 8) and tuple(fc2_w.shape) == (12, 12):
        wargs = _ck_micro_weight_args_h(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
        _custom_flat_pass2_cwh_kernel[(b2_tid.numel(),)](
            b2_tid, b2_loc, b2_flt, t_numels, w_ptrs, g_ptrs, u_ptrs,
            flat_m1, flat_m2, flat_v, flat_pdw, flat_dema, cos_stats_out,
            _ck_pack_h2(gamma_all), _ck_pack_h2(beta_all), g_base_all, g_wd_all, step_mult_all, c_gate_all,
            lr_2d, lr_1d, shape_scales, inv_g_all, w_rms_all, inv_u_all,
            inv_bc1_t, inv_bc2_t, inv_bcv_t, rs_p, rs_n,
            *wargs,
            HAS_PREV=has_prev, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16,
            USE_CAUTIOUS=use_cautious, SCALE_CORR=scale_corr, BLOCK=blk, FAST_ACT=True,
            ROW_SCALE=row_scale, num_warps=warps,
        )
        return True
    if impl in ("cw", "cwfast") and tuple(fc1_w.shape) == (12, 8) and tuple(fc2_w.shape) == (12, 12):
        wargs = _ck_micro_weight_args(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
        _custom_flat_pass2_cw_kernel[(b2_tid.numel(),)](
            b2_tid, b2_loc, b2_flt, t_numels, w_ptrs, g_ptrs, u_ptrs,
            flat_m1, flat_m2, flat_v, flat_pdw, flat_dema, cos_stats_out,
            gamma_all, beta_all, g_base_all, g_wd_all, step_mult_all, c_gate_all,
            lr_2d, lr_1d, shape_scales, inv_g_all, w_rms_all, inv_u_all,
            inv_bc1_t, inv_bc2_t, inv_bcv_t, rs_p, rs_n,
            *wargs,
            HAS_PREV=has_prev, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16,
            USE_CAUTIOUS=use_cautious, SCALE_CORR=scale_corr, BLOCK=blk, FAST_ACT=(impl == "cwfast"),
            ROW_SCALE=row_scale, num_warps=warps,
        )
        return True
    _custom_flat_pass2_kernel[(b2_tid.numel(),)](
        b2_tid, b2_loc, b2_flt, t_numels, w_ptrs, g_ptrs, u_ptrs,
        flat_m1, flat_m2, flat_v, flat_pdw, flat_dema, cos_stats_out,
        fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b,
        gamma_all, beta_all, g_base_all, g_wd_all, step_mult_all, c_gate_all,
        lr_2d, lr_1d, shape_scales, inv_g_all, w_rms_all, inv_u_all,
        inv_bc1_t, inv_bc2_t, inv_bcv_t, rs_p, rs_n,
        HAS_PREV=has_prev, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16,
        USE_CAUTIOUS=use_cautious, SCALE_CORR=scale_corr, BLOCK=blk, ROW_SCALE=row_scale, num_warps=warps,
    )
    return True
