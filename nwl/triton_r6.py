"""
R6 Fused GPU Execution Kernel for NWL-2 (`nwl/triton_r6.py`)
============================================================
Extends R5.1 with zero extra kernel launches:
  1) `batched_normuon_group_inplace_r6`:
     - Zero-stack in-place `torch.baddbmm` Polar Express (native BF16 on SM 8.0+, FP16 on SM 7.x)
     - Extracts `spec_cond` (log1p(||A0||_F / trace(A0)) proxy of inverse sqrt effective rank)
       directly from the step-0 Gram matrix `A0 = X0 @ X0^T` at ~zero cost!
  2) `triton_r6_flat_pass1`:
     - Single global launch: updates FP16 `m1, m2` and FP32 `v`, packs Nesterov `g_nes`,
       and outputs 6 stats per tensor (`w_sq, g_sq, m1_bc_sq, g_max, gz_count, cautious_count`).
  3) `triton_r6_flat_pass2`:
     - Single global launch: FiLM Micro-MLP (`8->12->12->1`), optional **per-layer soft
       Cautious gate** (`where(g * m1 > 0, 1.0, 1.0 - c_gate)`), weight update, FP16 states,
       and exact cosine/RMS dot-products via `tl.atomic_add`.

R6-opt (measured on Tesla T4, see _temp/r6_opt_results.json):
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
from nwl.triton_fused import HAS_TRITON, build_flat_block_map

if HAS_TRITON:
    import triton
    import triton.language as tl
else:
    triton = None
    tl = None


if HAS_TRITON:
    @triton.jit
    def _r6_skinny_gram_kernel(
        X_ptr, P_ptr, K, M, stride_b, stride_k, stride_m, n_tiles, S,
        MP: tl.constexpr, CK: tl.constexpr,
    ):
        """P[b, s] = sum over this program's CK-tiles of T^T T (T = [CK, MP], FP32 accumulate).
        No atomics: partials are reduced afterwards (P.sum(1))."""
        b = tl.program_id(0)
        s = tl.program_id(1)
        offm = tl.arange(0, MP)
        acc = tl.zeros((MP, MP), dtype=tl.float32)
        for t in range(0, n_tiles):
            offk = (s * n_tiles + t) * CK + tl.arange(0, CK)
            msk = (offk[:, None] < K) & (offm[None, :] < M)
            T = tl.load(X_ptr + b * stride_b + offk[:, None] * stride_k + offm[None, :] * stride_m, mask=msk, other=0.0)
            acc += tl.dot(tl.trans(T), T, out_dtype=tl.float32)
        tl.store(P_ptr + (b * S + s) * MP * MP + offm[:, None] * MP + offm[None, :], acc)

    @triton.jit
    def _r6_skinny_step_kernel(
        Xin_ptr, Xout_ptr, Bm_ptr, Pnext_ptr, scale_ptr, a,
        K, M, stride_b, stride_k, stride_m, n_tiles, S,
        MP: tl.constexpr, CK: tl.constexpr, IN_SCALE: tl.constexpr, GRAM: tl.constexpr,
        rowsq_ptr=None, inv_rowlen=1.0, ROWSQ: tl.constexpr = 0,
    ):
        """T' = a T + T Bm (Bm symmetric, so this is X' = aX + Bm X for wide and aX + X Bm for tall),
        rounded once to the working dtype; optionally accumulates the NEXT step's Gram partials from
        the rounded tile while it is still in registers (one read + one write of X per PE step)."""
        b = tl.program_id(0)
        s = tl.program_id(1)
        offm = tl.arange(0, MP)
        Bm = tl.load(Bm_ptr + b * MP * MP + offm[:, None] * MP + offm[None, :])
        sc = tl.load(scale_ptr + b)
        acc = tl.zeros((MP, MP), dtype=tl.float32)
        racc = tl.zeros((MP,), dtype=tl.float32)
        for t in range(0, n_tiles):
            offk = (s * n_tiles + t) * CK + tl.arange(0, CK)
            msk = (offk[:, None] < K) & (offm[None, :] < M)
            offs = b * stride_b + offk[:, None] * stride_k + offm[None, :] * stride_m
            T = tl.load(Xin_ptr + offs, mask=msk, other=0.0)
            if IN_SCALE:
                # fused step-0 normalisation: X0 = round(G * inv_n), identical to the cuBLAS path
                T = (T.to(tl.float32) * sc).to(Xout_ptr.dtype.element_ty)
            Y = a * T.to(tl.float32) + tl.dot(T, Bm, out_dtype=tl.float32)
            Yw = Y.to(Xout_ptr.dtype.element_ty)
            tl.store(Xout_ptr + offs, Yw, mask=msk)
            if GRAM:
                acc += tl.dot(tl.trans(Yw), Yw, out_dtype=tl.float32)
            if ROWSQ == 1:
                # tall: a matrix row is one K-index -> mean over its M entries, stored directly
                Yf = Yw.to(tl.float32)
                tl.store(rowsq_ptr + b * K + offk, tl.sum(Yf * Yf, axis=1) * inv_rowlen, mask=offk < K)
            if ROWSQ == 2:
                # wide: a matrix row is one M-index -> per-program partial over its K-tiles
                Yf = Yw.to(tl.float32)
                racc += tl.sum(Yf * Yf, axis=0)
        if GRAM:
            tl.store(Pnext_ptr + (b * S + s) * MP * MP + offm[:, None] * MP + offm[None, :], acc)
        if ROWSQ == 2:
            tl.store(rowsq_ptr + (b * S + s) * MP + offm, racc * inv_rowlen)


if HAS_TRITON:
    @triton.jit
    def _r6_bscale_kernel(X_ptr, Y_ptr, S_ptr, N, BLOCK: tl.constexpr):
        """Y[b] = round(X[b] * s[b]) with FP32 math (== torch.mul(fp16, fp32[B,1,1], out=fp16)),
        vectorised; torch takes a slow non-vectorised mixed-dtype broadcast path for this."""
        b = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        msk = offs < N
        s = tl.load(S_ptr + b)
        x = tl.load(X_ptr + b * N + offs, mask=msk, other=0.0)
        tl.store(Y_ptr + b * N + offs, (x.to(tl.float32) * s).to(Y_ptr.dtype.element_ty), mask=msk)


if HAS_TRITON:
    @triton.jit
    def _r6_normuon_tail_kernel(rowsq_ptr, v_ptr, rs_out_ptr, inv_u_all_ptr, spec_all_ptr, spec_in_ptr, tids_ptr,
                                R, beta2, HAS_V: tl.constexpr, WRITE_SPEC: tl.constexpr, BLOCK_R: tl.constexpr):
        """One program per matrix b: the whole NorMuon tail of `batched_normuon_group_inplace_r6`
        (V EMA, guarded rsqrt row scale, RMS-restoring ratio, inv_u, spec_cond scatter) in one launch
        instead of ~30 tiny torch kernels. Same FP32 formulas; only reduction order differs."""
        b = tl.program_id(0)
        base = b * R
        acc_o = tl.zeros((BLOCK_R,), dtype=tl.float32)
        acc_n = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for start in range(0, R, BLOCK_R):
            offs = start + tl.arange(0, BLOCK_R)
            msk = offs < R
            rsq = tl.load(rowsq_ptr + base + offs, mask=msk, other=0.0)
            if HAS_V:
                v = tl.load(v_ptr + base + offs, mask=msk, other=0.0) * beta2 + rsq * (1.0 - beta2)
            else:
                v = rsq
            tl.store(v_ptr + base + offs, v, mask=msk)
            ss = tl.where(v > 1e-12, 1.0 / tl.sqrt(tl.maximum(v, 1e-10)), 0.0)
            acc_o += rsq
            acc_n += tl.where(msk, rsq * ss * ss, 0.0)
        orig = tl.sqrt(tl.sum(acc_o, axis=0) / R + 1e-12)
        new = tl.sqrt(tl.sum(acc_n, axis=0) / R + 1e-12)
        ratio = tl.where(orig > 1e-10, orig / tl.maximum(new, 1e-8), 0.0)
        ratio = tl.minimum(tl.maximum(ratio, 0.0), 1e3)
        for start in range(0, R, BLOCK_R):
            offs = start + tl.arange(0, BLOCK_R)
            msk = offs < R
            v = tl.load(v_ptr + base + offs, mask=msk, other=0.0)
            ss = tl.where(v > 1e-12, 1.0 / tl.sqrt(tl.maximum(v, 1e-10)), 0.0)
            tl.store(rs_out_ptr + base + offs, ss * ratio, mask=msk)
        inv_u = tl.where(orig > 1e-10, 1.0 / tl.maximum(orig, 1e-6), 0.0)
        inv_u = tl.where(inv_u == inv_u, inv_u, 0.0)                      # nan_to_num(nan=0)
        inv_u = tl.where(tl.abs(inv_u) < float("inf"), inv_u, 0.0)        # (+-inf -> 0)
        tid = tl.load(tids_ptr + b)
        tl.store(inv_u_all_ptr + tid, inv_u)
        if WRITE_SPEC:
            tl.store(spec_all_ptr + tid, tl.load(spec_in_ptr + b))


def _r6_bscale(X0: torch.Tensor, inv_n: torch.Tensor, out: torch.Tensor) -> None:
    Bn = X0.size(0)
    N = X0[0].numel()
    if (R6_FAST_BSCALE and HAS_TRITON and X0.is_cuda and X0.is_contiguous() and out.is_contiguous()
            and X0.dtype in (torch.float16, torch.bfloat16) and out.dtype == X0.dtype):
        blk = 2048
        _r6_bscale_kernel[(Bn, triton.cdiv(N, blk))](X0, out, inv_n.reshape(-1).contiguous(), N, BLOCK=blk, num_warps=4)
    else:
        torch.mul(X0, inv_n, out=out)


R6_FAST_BSCALE = True
R6_FUSED_TAIL = True         # NorMuon tail (V, row scale, inv_u, spec scatter) in one Triton kernel
R6_SKINNY_MAX_M = 32       # Triton skinny Polar-Express path for min(r, c) <= this
R6_SKINNY_MIN_K = 512       # ... and max(r, c) >= this (cuBLAS is fine below)
R6_SKINNY_CK = 64
R6_SKINNY_TARGET_PROGS = 320  # ~8 CTAs per T4 SM
R6_SKINNY_NW_WIDE = 2
R6_SKINNY_CK_TALL = 64
R6_SKINNY_NW_TALL = 2
R6_SKINNY_TP_WIDE = 320
R6_SKINNY_TP_TALL = 320
R6_SKINNY_GRAM_STEP_WIDE = True
R6_SKINNY_GRAM_STEP_TALL = False
R6_SKINNY_ROWSQ = True       # NorMuon row stats from the last skinny PE step (no torch row-norm pass)


def _r6_skinny_ok(G: torch.Tensor) -> bool:
    if not (HAS_TRITON and G.is_cuda and G.dim() == 3 and G.is_contiguous()):
        return False
    m, K = min(G.size(1), G.size(2)), max(G.size(1), G.size(2))
    return m <= R6_SKINNY_MAX_M and K >= R6_SKINNY_MIN_K


@torch.no_grad()
def _r6_skinny_polar_express(G_batch: torch.Tensor, steps: int, dtype: torch.dtype,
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
        CK, nw, tp = R6_SKINNY_CK_TALL, R6_SKINNY_NW_TALL, R6_SKINNY_TP_TALL
    else:
        CK, nw, tp = R6_SKINNY_CK, R6_SKINNY_NW_WIDE, R6_SKINNY_TP_WIDE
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
    step_gram = inplace and (Xin is G_batch) and (R6_SKINNY_GRAM_STEP_TALL if tall else R6_SKINNY_GRAM_STEP_WIDE)
    if step_gram:
        # Gram of the raw input via the step kernel with a=1, B=0 (Y == T exactly, written back in
        # place): its in-register Gram path is 2-3x faster on SM75 than tl.trans of a loaded tile.
        Z = torch.zeros((Bn, MP, MP), dtype=dtype, device=dev)
        one = torch.ones(Bn, dtype=torch.float32, device=dev)
        _r6_skinny_step_kernel[(Bn, S)](
            Xin, Xin, Z, P, one, 1.0, K, m, sb, sk, sm, n_tiles, S,
            MP=MP, CK=CK, IN_SCALE=False, GRAM=True, rowsq_ptr=P, inv_rowlen=1.0, ROWSQ=0, num_warps=nw,
        )
    else:
        _r6_skinny_gram_kernel[(Bn, S)](Xin, P, K, m, sb, sk, sm, n_tiles, S, MP=MP, CK=CK, num_warps=nw)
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
    # R6-opt: the NorMuon row statistic mean_j(U_ij^2) is produced by the LAST step kernel from the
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
        _r6_skinny_step_kernel[(Bn, S)](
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

    R6-opt: tall matrices (r > c) are iterated in their Gram form `A = X^T X`, `X' = aX + X B`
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

    if R6_SKINNY_MAX_M > 0 and dtype != torch.float32 and _r6_skinny_ok(G_batch):
        return _r6_skinny_polar_express(G_batch, steps, dtype, inplace=inplace, row_sq_out=row_sq_out)

    B = G_batch.size(0)
    X0 = G_batch if G_batch.dtype == dtype else G_batch.to(dtype)
    # square: X p(X^T X) == p(X X^T) X, and the X^T X (TN) GEMM is ~30% faster on SM75
    tall = X0.size(1) > X0.size(2) or (R6_PE_FOLD_A and X0.size(1) == X0.size(2))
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
        _r6_bscale(X0, inv_n, X)             # FP32 math, single FP16 rounding (== (X.float()*inv_n).to(fp16))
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
        if R6_PE_FOLD_A:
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
def batched_normuon_group_inplace_r6(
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
    UNSCALED Polar-Express output (the R6 Pass-2 applies the factor in FP32, ROW_SCALE path).

    R6-opt: the row-variance scale and the RMS-restoring ratio are folded into ONE per-row FP32
    factor and applied with a single `mul(out=U_out)`. `mean(U_out^2)` is obtained analytically
    as `mean_i(row_sq_i * s_i^2)` (no extra pass over U, no FP16 `U*U` temporaries). This is
    also safer: the combined factor is formed in FP32 before touching FP16, so a huge
    `rsqrt(V)` can no longer overflow U_out to +inf before the ratio pulls it back.
    """
    # `inplace_g=True`: Polar Express may use G_b as work memory (contents destroyed) and U_out may
    # be G_b itself (the R6 runtime does this to drop the separate U buffers).
    fused_rs = (R6_SKINNY_ROWSQ and G_b.is_cuda and R6_SKINNY_MAX_M > 0 and _r6_skinny_ok(G_b)
                and steps > 0)
    row_sq = torch.empty((G_b.size(0), G_b.size(1), 1), dtype=torch.float32, device=G_b.device) if fused_rs else None
    U_b, spec_cond = batched_polar_express_with_cond(G_b, steps=steps, inplace=inplace_g, row_sq_out=row_sq)
    u_dtype = U_b.dtype
    n_cols = U_b.size(2)
    if not fused_rs:
        row_sq = torch.linalg.vector_norm(U_b, dim=2, keepdim=True, dtype=torch.float32).square_().div_(n_cols)
    if (scatter_out is not None and row_scale_out is not None and R6_FUSED_TAIL and HAS_TRITON and G_b.is_cuda
            and V_b.is_contiguous() and row_scale_out.is_contiguous() and V_b.dtype == torch.float32):
        if U_b.data_ptr() != U_out.data_ptr():
            U_out.copy_(U_b)
        tids, inv_u_all, spec_all = scatter_out
        Bn, R = G_b.size(0), G_b.size(1)
        _r6_normuon_tail_kernel[(Bn,)](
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


if HAS_TRITON:
    @triton.jit
    def _triton_r6_flat_pass1_kernel(
        block_tid_ptr, block_loc_ptr, block_flt_ptr, tensor_n_ptr,
        w_ptrs_ptr, g_ptrs_ptr, bmm_out_ptrs_ptr,
        flat_m1_ptr, flat_m2_ptr, flat_v_ptr,
        stats_ptr,       # [n_t, 6] fp32: [w_sq, g_sq, m1_bc_sq, g_max, gz_count, cautious_count]
        inv_bc1_ptr,
        inv_bc2_ptr,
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

        w_base = w_addr.to(tl.pointer_type(tl.bfloat16)) if W_BF16 else w_addr.to(tl.pointer_type(tl.float32))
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
        cautious_hit = tl.where(mask & (g * m1 > 0.0), 1.0, 0.0)

        s_base = stats_ptr + tid * 6
        tl.atomic_add(s_base + 0, tl.sum(w * w, axis=0))
        tl.atomic_add(s_base + 1, tl.sum(g * g, axis=0))
        tl.atomic_add(s_base + 2, tl.sum(m1_bc * m1_bc, axis=0))
        tl.atomic_max(s_base + 3, tl.max(tl.where(mask, abs_g, 0.0), axis=0))
        tl.atomic_add(s_base + 4, tl.sum(gz, axis=0))
        tl.atomic_add(s_base + 5, tl.sum(cautious_hit, axis=0))


    @triton.jit
    def _triton_r6_flat_pass2_kernel(
        block_tid_ptr, block_loc_ptr, block_flt_ptr, tensor_n_ptr,
        w_ptrs_ptr, g_ptrs_ptr, u_ptrs_ptr,
        flat_m1_ptr, flat_m2_ptr, flat_v_ptr,
        flat_pdw_ptr, flat_dema_ptr,
        cos_stats_ptr,   # [n_t, 5] fp32
        fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr, out_w_ptr, out_b_ptr,
        gamma_all_ptr, beta_all_ptr,
        g_base_all_ptr, g_wd_all_ptr, step_mult_all_ptr, c_gate_all_ptr,
        lr_2d_ptr, lr_1d_ptr, shape_scales_ptr,
        inv_g_all_ptr, w_rms_all_ptr, inv_u_all_ptr,
        inv_bc1_ptr, inv_bc2_ptr, inv_bcv_ptr,
        rs_ptrs_ptr, ncols_ptr,
        HAS_PREV: tl.constexpr,
        STATE_FP16: tl.constexpr,
        U_FP16: tl.constexpr,
        W_BF16: tl.constexpr,
        USE_CAUTIOUS: tl.constexpr,
        SCALE_CORR: tl.constexpr,
        BLOCK: tl.constexpr,
        ROW_SCALE: tl.constexpr = False,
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

        w_base = w_addr.to(tl.pointer_type(tl.bfloat16)) if W_BF16 else w_addr.to(tl.pointer_type(tl.float32))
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
            u_base = u_addr.to(tl.pointer_type(tl.float16)) if U_FP16 else u_addr.to(tl.pointer_type(tl.bfloat16))
            u_raw = tl.load(u_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
            if ROW_SCALE:
                # R6-opt: NorMuon row scale applied here in FP32 (no separate U*scale pass)
                rs_base = tl.load(rs_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
                nc = tl.load(ncols_ptr + tid)
                u_raw = u_raw * tl.load(rs_base + loc_offs // nc, mask=mask, other=0.0)
            u_f = tl.minimum(tl.maximum(u_raw * inv_u, -5.0), 5.0)
            base_dir = u_raw
            base_lr = tl.load(lr_2d_ptr)
            corr_scale = (1.0 / tl.maximum(inv_u, 1e-6)) if SCALE_CORR else 1.0
        else:
            u_f = adam_dir
            base_dir = adam_dir
            base_lr = tl.load(lr_1d_ptr)
            corr_scale = 1.0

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

        if SCALE_CORR:
            # Scale-invariant residual: prevents O(1) rank-1 DC shift from dominating wide Polar-Express matrices!
            corr_eff = (corr - out_b) if (u_addr != 0) else corr
            direction = g_b * base_dir + 0.15 * corr_scale * corr_eff
        else:
            direction = g_b * base_dir + 0.25 * corr
        if USE_CAUTIOUS:
            c_gate = tl.load(c_gate_all_ptr + tid)
            # Soft Cautious mask: preserves sign agreement (g * direction > 0), damps opposing coords
            c_mask = tl.where(g * direction > 0.0, 1.0, 1.0 - c_gate)
            direction = direction * c_mask

        dw = -base_lr * shape_scale * step_mult * direction - g_wd * base_lr * w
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
        else:
            new_dema = dw

        if STATE_FP16:
            tl.store(flat_dema_ptr + flt_offs, new_dema.to(tl.float16), mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw.to(tl.float16), mask=mask)
        else:
            tl.store(flat_dema_ptr + flt_offs, new_dema, mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw, mask=mask)


    @triton.jit
    def _r6_log(x, FAST: tl.constexpr):
        if FAST:
            # hardware log2 (abs err ~2^-22) * ln 2
            return tl.inline_asm_elementwise("lg2.approx.f32 $0, $1;", "=f,f", [x],
                                             dtype=tl.float32, is_pure=True, pack=1) * 0.6931471805599453
        else:
            return tl.log(x)

    @triton.jit
    def _r6_tanh(x, FAST: tl.constexpr):
        if FAST:
            # R6-opt cwfast: SM75+ hardware tanh (1 MUFU op, max rel err ~2^-11)
            return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x],
                                             dtype=tl.float32, is_pure=True, pack=1)
        else:
            e2 = tl.exp(2.0 * x)
            return (e2 - 1.0) / (e2 + 1.0)

    @triton.jit
    def _r6_silu(x, FAST: tl.constexpr):
        if FAST:
            return 0.5 * x * (1.0 + _r6_tanh(0.5 * x, True))   # x*sigmoid(x) == x/2*(1+tanh(x/2))
        else:
            return x * tl.sigmoid(x)

    @triton.jit
    def _triton_r6_flat_pass2_cw_kernel(
        block_tid_ptr, block_loc_ptr, block_flt_ptr, tensor_n_ptr,
    w_ptrs_ptr, g_ptrs_ptr, u_ptrs_ptr,
    flat_m1_ptr, flat_m2_ptr, flat_v_ptr,
    flat_pdw_ptr, flat_dema_ptr,
    cos_stats_ptr,
    gamma_all_ptr, beta_all_ptr,
    g_base_all_ptr, g_wd_all_ptr, step_mult_all_ptr, c_gate_all_ptr,
    lr_2d_ptr, lr_1d_ptr, shape_scales_ptr,
    inv_g_all_ptr, w_rms_all_ptr, inv_u_all_ptr,
    inv_bc1_ptr, inv_bc2_ptr, inv_bcv_ptr,
    rs_ptrs_ptr, ncols_ptr,
        W1_0_0, W1_0_1, W1_0_2, W1_0_3, W1_0_4, W1_0_5, W1_0_6, W1_0_7, W1_1_0, W1_1_1, W1_1_2, W1_1_3,
        W1_1_4, W1_1_5, W1_1_6, W1_1_7, W1_2_0, W1_2_1, W1_2_2, W1_2_3, W1_2_4, W1_2_5, W1_2_6, W1_2_7,
        W1_3_0, W1_3_1, W1_3_2, W1_3_3, W1_3_4, W1_3_5, W1_3_6, W1_3_7, W1_4_0, W1_4_1, W1_4_2, W1_4_3,
        W1_4_4, W1_4_5, W1_4_6, W1_4_7, W1_5_0, W1_5_1, W1_5_2, W1_5_3, W1_5_4, W1_5_5, W1_5_6, W1_5_7,
        W1_6_0, W1_6_1, W1_6_2, W1_6_3, W1_6_4, W1_6_5, W1_6_6, W1_6_7, W1_7_0, W1_7_1, W1_7_2, W1_7_3,
        W1_7_4, W1_7_5, W1_7_6, W1_7_7, W1_8_0, W1_8_1, W1_8_2, W1_8_3, W1_8_4, W1_8_5, W1_8_6, W1_8_7,
        W1_9_0, W1_9_1, W1_9_2, W1_9_3, W1_9_4, W1_9_5, W1_9_6, W1_9_7, W1_10_0, W1_10_1, W1_10_2, W1_10_3,
        W1_10_4, W1_10_5, W1_10_6, W1_10_7, W1_11_0, W1_11_1, W1_11_2, W1_11_3, W1_11_4, W1_11_5, W1_11_6, W1_11_7,
        B1_0, B1_1, B1_2, B1_3, B1_4, B1_5, B1_6, B1_7, B1_8, B1_9, B1_10, B1_11,
        W2_0_0, W2_0_1, W2_0_2, W2_0_3, W2_0_4, W2_0_5, W2_0_6, W2_0_7, W2_0_8, W2_0_9, W2_0_10, W2_0_11,
        W2_1_0, W2_1_1, W2_1_2, W2_1_3, W2_1_4, W2_1_5, W2_1_6, W2_1_7, W2_1_8, W2_1_9, W2_1_10, W2_1_11,
        W2_2_0, W2_2_1, W2_2_2, W2_2_3, W2_2_4, W2_2_5, W2_2_6, W2_2_7, W2_2_8, W2_2_9, W2_2_10, W2_2_11,
        W2_3_0, W2_3_1, W2_3_2, W2_3_3, W2_3_4, W2_3_5, W2_3_6, W2_3_7, W2_3_8, W2_3_9, W2_3_10, W2_3_11,
        W2_4_0, W2_4_1, W2_4_2, W2_4_3, W2_4_4, W2_4_5, W2_4_6, W2_4_7, W2_4_8, W2_4_9, W2_4_10, W2_4_11,
        W2_5_0, W2_5_1, W2_5_2, W2_5_3, W2_5_4, W2_5_5, W2_5_6, W2_5_7, W2_5_8, W2_5_9, W2_5_10, W2_5_11,
        W2_6_0, W2_6_1, W2_6_2, W2_6_3, W2_6_4, W2_6_5, W2_6_6, W2_6_7, W2_6_8, W2_6_9, W2_6_10, W2_6_11,
        W2_7_0, W2_7_1, W2_7_2, W2_7_3, W2_7_4, W2_7_5, W2_7_6, W2_7_7, W2_7_8, W2_7_9, W2_7_10, W2_7_11,
        W2_8_0, W2_8_1, W2_8_2, W2_8_3, W2_8_4, W2_8_5, W2_8_6, W2_8_7, W2_8_8, W2_8_9, W2_8_10, W2_8_11,
        W2_9_0, W2_9_1, W2_9_2, W2_9_3, W2_9_4, W2_9_5, W2_9_6, W2_9_7, W2_9_8, W2_9_9, W2_9_10, W2_9_11,
        W2_10_0, W2_10_1, W2_10_2, W2_10_3, W2_10_4, W2_10_5, W2_10_6, W2_10_7, W2_10_8, W2_10_9, W2_10_10, W2_10_11,
        W2_11_0, W2_11_1, W2_11_2, W2_11_3, W2_11_4, W2_11_5, W2_11_6, W2_11_7, W2_11_8, W2_11_9, W2_11_10, W2_11_11,
        B2_0, B2_1, B2_2, B2_3, B2_4, B2_5, B2_6, B2_7, B2_8, B2_9, B2_10, B2_11,
        OW_0, OW_1, OW_2, OW_3, OW_4, OW_5, OW_6, OW_7, OW_8, OW_9, OW_10, OW_11,
        OB,
        HAS_PREV: tl.constexpr,
    STATE_FP16: tl.constexpr,
    U_FP16: tl.constexpr,
    W_BF16: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    SCALE_CORR: tl.constexpr,
    BLOCK: tl.constexpr,
    FAST_ACT: tl.constexpr = False,
    ROW_SCALE: tl.constexpr = False,
    ):
        """R6-opt Pass-2: identical math/op order to `_triton_r6_flat_pass2_kernel`, but the 277
        Micro-MLP weights arrive as scalar kernel arguments (constant bank, free FMA operand) instead
        of ~300 per-thread scalar global loads. GENERATED by r6_opt_gen_p2c.py - do not hand-edit."""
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

        w_base = w_addr.to(tl.pointer_type(tl.bfloat16)) if W_BF16 else w_addr.to(tl.pointer_type(tl.float32))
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
        out_b = OB

        w = tl.load(w_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(flat_m1_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bc1
        m2 = tl.load(flat_m2_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bc2
        v = tl.load(flat_v_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bcv
        rms = tl.sqrt(v + 1e-12)
        adam_dir = tl.minimum(tl.maximum(m1 / (rms + 1e-6), -5.0), 5.0)

        if u_addr != 0:
            inv_u = tl.load(inv_u_all_ptr + tid)
            u_base = u_addr.to(tl.pointer_type(tl.float16)) if U_FP16 else u_addr.to(tl.pointer_type(tl.bfloat16))
            u_raw = tl.load(u_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
            if ROW_SCALE:
                # R6-opt: NorMuon row scale applied here in FP32 (no separate U*scale pass)
                rs_base = tl.load(rs_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
                nc = tl.load(ncols_ptr + tid)
                u_raw = u_raw * tl.load(rs_base + loc_offs // nc, mask=mask, other=0.0)
            u_f = tl.minimum(tl.maximum(u_raw * inv_u, -5.0), 5.0)
            base_dir = u_raw
            base_lr = tl.load(lr_2d_ptr)
            corr_scale = (1.0 / tl.maximum(inv_u, 1e-6)) if SCALE_CORR else 1.0
        else:
            u_f = adam_dir
            base_dir = adam_dir
            base_lr = tl.load(lr_1d_ptr)
            corr_scale = 1.0

        gs = g * inv_g
        m1s = m1 * inv_g
        m2s = m2 * inv_g
        f0 = _r6_log(gs + tl.sqrt(gs * gs + 1.0), FAST_ACT)
        f1 = _r6_log(m1s + tl.sqrt(m1s * m1s + 1.0), FAST_ACT)
        f2 = _r6_log(m2s + tl.sqrt(m2s * m2s + 1.0), FAST_ACT)
        f3 = tl.minimum(tl.maximum(_r6_log(rms * inv_g + 1e-4, FAST_ACT) * (0.4342944819 / 3.0), -2.0), 2.0)
        f4 = adam_dir
        f5 = tl.minimum(tl.maximum(w / (w_rms + 1e-6), -5.0), 5.0)
        t_in = tl.minimum(tl.maximum(gs * 5.0, -10.0), 10.0)
        f6 = _r6_tanh(t_in, FAST_ACT)
        f7 = u_f

        gamma_ptr = gamma_all_ptr + tid * 12
        beta_ptr = beta_all_ptr + tid * 12
        a0 = B1_0 + W1_0_0 * f0 + W1_0_1 * f1 + W1_0_2 * f2 + W1_0_3 * f3 + W1_0_4 * f4 + W1_0_5 * f5 + W1_0_6 * f6 + W1_0_7 * f7
        a0 = a0 * tl.load(gamma_ptr + 0) + tl.load(beta_ptr + 0)
        h0 = _r6_silu(a0, FAST_ACT)
        a1 = B1_1 + W1_1_0 * f0 + W1_1_1 * f1 + W1_1_2 * f2 + W1_1_3 * f3 + W1_1_4 * f4 + W1_1_5 * f5 + W1_1_6 * f6 + W1_1_7 * f7
        a1 = a1 * tl.load(gamma_ptr + 1) + tl.load(beta_ptr + 1)
        h1 = _r6_silu(a1, FAST_ACT)
        a2 = B1_2 + W1_2_0 * f0 + W1_2_1 * f1 + W1_2_2 * f2 + W1_2_3 * f3 + W1_2_4 * f4 + W1_2_5 * f5 + W1_2_6 * f6 + W1_2_7 * f7
        a2 = a2 * tl.load(gamma_ptr + 2) + tl.load(beta_ptr + 2)
        h2 = _r6_silu(a2, FAST_ACT)
        a3 = B1_3 + W1_3_0 * f0 + W1_3_1 * f1 + W1_3_2 * f2 + W1_3_3 * f3 + W1_3_4 * f4 + W1_3_5 * f5 + W1_3_6 * f6 + W1_3_7 * f7
        a3 = a3 * tl.load(gamma_ptr + 3) + tl.load(beta_ptr + 3)
        h3 = _r6_silu(a3, FAST_ACT)
        a4 = B1_4 + W1_4_0 * f0 + W1_4_1 * f1 + W1_4_2 * f2 + W1_4_3 * f3 + W1_4_4 * f4 + W1_4_5 * f5 + W1_4_6 * f6 + W1_4_7 * f7
        a4 = a4 * tl.load(gamma_ptr + 4) + tl.load(beta_ptr + 4)
        h4 = _r6_silu(a4, FAST_ACT)
        a5 = B1_5 + W1_5_0 * f0 + W1_5_1 * f1 + W1_5_2 * f2 + W1_5_3 * f3 + W1_5_4 * f4 + W1_5_5 * f5 + W1_5_6 * f6 + W1_5_7 * f7
        a5 = a5 * tl.load(gamma_ptr + 5) + tl.load(beta_ptr + 5)
        h5 = _r6_silu(a5, FAST_ACT)
        a6 = B1_6 + W1_6_0 * f0 + W1_6_1 * f1 + W1_6_2 * f2 + W1_6_3 * f3 + W1_6_4 * f4 + W1_6_5 * f5 + W1_6_6 * f6 + W1_6_7 * f7
        a6 = a6 * tl.load(gamma_ptr + 6) + tl.load(beta_ptr + 6)
        h6 = _r6_silu(a6, FAST_ACT)
        a7 = B1_7 + W1_7_0 * f0 + W1_7_1 * f1 + W1_7_2 * f2 + W1_7_3 * f3 + W1_7_4 * f4 + W1_7_5 * f5 + W1_7_6 * f6 + W1_7_7 * f7
        a7 = a7 * tl.load(gamma_ptr + 7) + tl.load(beta_ptr + 7)
        h7 = _r6_silu(a7, FAST_ACT)
        a8 = B1_8 + W1_8_0 * f0 + W1_8_1 * f1 + W1_8_2 * f2 + W1_8_3 * f3 + W1_8_4 * f4 + W1_8_5 * f5 + W1_8_6 * f6 + W1_8_7 * f7
        a8 = a8 * tl.load(gamma_ptr + 8) + tl.load(beta_ptr + 8)
        h8 = _r6_silu(a8, FAST_ACT)
        a9 = B1_9 + W1_9_0 * f0 + W1_9_1 * f1 + W1_9_2 * f2 + W1_9_3 * f3 + W1_9_4 * f4 + W1_9_5 * f5 + W1_9_6 * f6 + W1_9_7 * f7
        a9 = a9 * tl.load(gamma_ptr + 9) + tl.load(beta_ptr + 9)
        h9 = _r6_silu(a9, FAST_ACT)
        a10 = B1_10 + W1_10_0 * f0 + W1_10_1 * f1 + W1_10_2 * f2 + W1_10_3 * f3 + W1_10_4 * f4 + W1_10_5 * f5 + W1_10_6 * f6 + W1_10_7 * f7
        a10 = a10 * tl.load(gamma_ptr + 10) + tl.load(beta_ptr + 10)
        h10 = _r6_silu(a10, FAST_ACT)
        a11 = B1_11 + W1_11_0 * f0 + W1_11_1 * f1 + W1_11_2 * f2 + W1_11_3 * f3 + W1_11_4 * f4 + W1_11_5 * f5 + W1_11_6 * f6 + W1_11_7 * f7
        a11 = a11 * tl.load(gamma_ptr + 11) + tl.load(beta_ptr + 11)
        h11 = _r6_silu(a11, FAST_ACT)
        corr = out_b + tl.zeros((BLOCK,), dtype=tl.float32)
        z0 = B2_0 + W2_0_0 * h0 + W2_0_1 * h1 + W2_0_2 * h2 + W2_0_3 * h3 + W2_0_4 * h4 + W2_0_5 * h5 + W2_0_6 * h6 + W2_0_7 * h7 + W2_0_8 * h8 + W2_0_9 * h9 + W2_0_10 * h10 + W2_0_11 * h11 + h0
        corr += OW_0 * (_r6_silu(z0, FAST_ACT))
        z1 = B2_1 + W2_1_0 * h0 + W2_1_1 * h1 + W2_1_2 * h2 + W2_1_3 * h3 + W2_1_4 * h4 + W2_1_5 * h5 + W2_1_6 * h6 + W2_1_7 * h7 + W2_1_8 * h8 + W2_1_9 * h9 + W2_1_10 * h10 + W2_1_11 * h11 + h1
        corr += OW_1 * (_r6_silu(z1, FAST_ACT))
        z2 = B2_2 + W2_2_0 * h0 + W2_2_1 * h1 + W2_2_2 * h2 + W2_2_3 * h3 + W2_2_4 * h4 + W2_2_5 * h5 + W2_2_6 * h6 + W2_2_7 * h7 + W2_2_8 * h8 + W2_2_9 * h9 + W2_2_10 * h10 + W2_2_11 * h11 + h2
        corr += OW_2 * (_r6_silu(z2, FAST_ACT))
        z3 = B2_3 + W2_3_0 * h0 + W2_3_1 * h1 + W2_3_2 * h2 + W2_3_3 * h3 + W2_3_4 * h4 + W2_3_5 * h5 + W2_3_6 * h6 + W2_3_7 * h7 + W2_3_8 * h8 + W2_3_9 * h9 + W2_3_10 * h10 + W2_3_11 * h11 + h3
        corr += OW_3 * (_r6_silu(z3, FAST_ACT))
        z4 = B2_4 + W2_4_0 * h0 + W2_4_1 * h1 + W2_4_2 * h2 + W2_4_3 * h3 + W2_4_4 * h4 + W2_4_5 * h5 + W2_4_6 * h6 + W2_4_7 * h7 + W2_4_8 * h8 + W2_4_9 * h9 + W2_4_10 * h10 + W2_4_11 * h11 + h4
        corr += OW_4 * (_r6_silu(z4, FAST_ACT))
        z5 = B2_5 + W2_5_0 * h0 + W2_5_1 * h1 + W2_5_2 * h2 + W2_5_3 * h3 + W2_5_4 * h4 + W2_5_5 * h5 + W2_5_6 * h6 + W2_5_7 * h7 + W2_5_8 * h8 + W2_5_9 * h9 + W2_5_10 * h10 + W2_5_11 * h11 + h5
        corr += OW_5 * (_r6_silu(z5, FAST_ACT))
        z6 = B2_6 + W2_6_0 * h0 + W2_6_1 * h1 + W2_6_2 * h2 + W2_6_3 * h3 + W2_6_4 * h4 + W2_6_5 * h5 + W2_6_6 * h6 + W2_6_7 * h7 + W2_6_8 * h8 + W2_6_9 * h9 + W2_6_10 * h10 + W2_6_11 * h11 + h6
        corr += OW_6 * (_r6_silu(z6, FAST_ACT))
        z7 = B2_7 + W2_7_0 * h0 + W2_7_1 * h1 + W2_7_2 * h2 + W2_7_3 * h3 + W2_7_4 * h4 + W2_7_5 * h5 + W2_7_6 * h6 + W2_7_7 * h7 + W2_7_8 * h8 + W2_7_9 * h9 + W2_7_10 * h10 + W2_7_11 * h11 + h7
        corr += OW_7 * (_r6_silu(z7, FAST_ACT))
        z8 = B2_8 + W2_8_0 * h0 + W2_8_1 * h1 + W2_8_2 * h2 + W2_8_3 * h3 + W2_8_4 * h4 + W2_8_5 * h5 + W2_8_6 * h6 + W2_8_7 * h7 + W2_8_8 * h8 + W2_8_9 * h9 + W2_8_10 * h10 + W2_8_11 * h11 + h8
        corr += OW_8 * (_r6_silu(z8, FAST_ACT))
        z9 = B2_9 + W2_9_0 * h0 + W2_9_1 * h1 + W2_9_2 * h2 + W2_9_3 * h3 + W2_9_4 * h4 + W2_9_5 * h5 + W2_9_6 * h6 + W2_9_7 * h7 + W2_9_8 * h8 + W2_9_9 * h9 + W2_9_10 * h10 + W2_9_11 * h11 + h9
        corr += OW_9 * (_r6_silu(z9, FAST_ACT))
        z10 = B2_10 + W2_10_0 * h0 + W2_10_1 * h1 + W2_10_2 * h2 + W2_10_3 * h3 + W2_10_4 * h4 + W2_10_5 * h5 + W2_10_6 * h6 + W2_10_7 * h7 + W2_10_8 * h8 + W2_10_9 * h9 + W2_10_10 * h10 + W2_10_11 * h11 + h10
        corr += OW_10 * (_r6_silu(z10, FAST_ACT))
        z11 = B2_11 + W2_11_0 * h0 + W2_11_1 * h1 + W2_11_2 * h2 + W2_11_3 * h3 + W2_11_4 * h4 + W2_11_5 * h5 + W2_11_6 * h6 + W2_11_7 * h7 + W2_11_8 * h8 + W2_11_9 * h9 + W2_11_10 * h10 + W2_11_11 * h11 + h11
        corr += OW_11 * (_r6_silu(z11, FAST_ACT))
        if SCALE_CORR:
            # Scale-invariant residual: prevents O(1) rank-1 DC shift from dominating wide Polar-Express matrices!
            corr_eff = (corr - out_b) if (u_addr != 0) else corr
            direction = g_b * base_dir + 0.15 * corr_scale * corr_eff
        else:
            direction = g_b * base_dir + 0.25 * corr
        if USE_CAUTIOUS:
            c_gate = tl.load(c_gate_all_ptr + tid)
            # Soft Cautious mask: preserves sign agreement (g * direction > 0), damps opposing coords
            c_mask = tl.where(g * direction > 0.0, 1.0, 1.0 - c_gate)
            direction = direction * c_mask

        dw = -base_lr * shape_scale * step_mult * direction - g_wd * base_lr * w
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
        else:
            new_dema = dw

        if STATE_FP16:
            tl.store(flat_dema_ptr + flt_offs, new_dema.to(tl.float16), mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw.to(tl.float16), mask=mask)
        else:
            tl.store(flat_dema_ptr + flt_offs, new_dema, mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw, mask=mask)

    _R6_P2H_PACKED_NAMES = ['W1P_0_0', 'W1P_0_1', 'W1P_0_2', 'W1P_0_3', 'W1P_0_4', 'W1P_0_5', 'W1P_0_6', 'W1P_0_7', 'W1P_1_0', 'W1P_1_1', 'W1P_1_2', 'W1P_1_3', 'W1P_1_4', 'W1P_1_5', 'W1P_1_6', 'W1P_1_7', 'W1P_2_0', 'W1P_2_1', 'W1P_2_2', 'W1P_2_3', 'W1P_2_4', 'W1P_2_5', 'W1P_2_6', 'W1P_2_7', 'W1P_3_0', 'W1P_3_1', 'W1P_3_2', 'W1P_3_3', 'W1P_3_4', 'W1P_3_5', 'W1P_3_6', 'W1P_3_7', 'W1P_4_0', 'W1P_4_1', 'W1P_4_2', 'W1P_4_3', 'W1P_4_4', 'W1P_4_5', 'W1P_4_6', 'W1P_4_7', 'W1P_5_0', 'W1P_5_1', 'W1P_5_2', 'W1P_5_3', 'W1P_5_4', 'W1P_5_5', 'W1P_5_6', 'W1P_5_7', 'W1P_6_0', 'W1P_6_1', 'W1P_6_2', 'W1P_6_3', 'W1P_6_4', 'W1P_6_5', 'W1P_6_6', 'W1P_6_7', 'W1P_7_0', 'W1P_7_1', 'W1P_7_2', 'W1P_7_3', 'W1P_7_4', 'W1P_7_5', 'W1P_7_6', 'W1P_7_7', 'W1P_8_0', 'W1P_8_1', 'W1P_8_2', 'W1P_8_3', 'W1P_8_4', 'W1P_8_5', 'W1P_8_6', 'W1P_8_7', 'W1P_9_0', 'W1P_9_1', 'W1P_9_2', 'W1P_9_3', 'W1P_9_4', 'W1P_9_5', 'W1P_9_6', 'W1P_9_7', 'W1P_10_0', 'W1P_10_1', 'W1P_10_2', 'W1P_10_3', 'W1P_10_4', 'W1P_10_5', 'W1P_10_6', 'W1P_10_7', 'W1P_11_0', 'W1P_11_1', 'W1P_11_2', 'W1P_11_3', 'W1P_11_4', 'W1P_11_5', 'W1P_11_6', 'W1P_11_7', 'B1P_0', 'B1P_1', 'B1P_2', 'B1P_3', 'B1P_4', 'B1P_5', 'B1P_6', 'B1P_7', 'B1P_8', 'B1P_9', 'B1P_10', 'B1P_11', 'W2P_0_0', 'W2P_0_1', 'W2P_0_2', 'W2P_0_3', 'W2P_0_4', 'W2P_0_5', 'W2P_0_6', 'W2P_0_7', 'W2P_0_8', 'W2P_0_9', 'W2P_0_10', 'W2P_0_11', 'W2P_1_0', 'W2P_1_1', 'W2P_1_2', 'W2P_1_3', 'W2P_1_4', 'W2P_1_5', 'W2P_1_6', 'W2P_1_7', 'W2P_1_8', 'W2P_1_9', 'W2P_1_10', 'W2P_1_11', 'W2P_2_0', 'W2P_2_1', 'W2P_2_2', 'W2P_2_3', 'W2P_2_4', 'W2P_2_5', 'W2P_2_6', 'W2P_2_7', 'W2P_2_8', 'W2P_2_9', 'W2P_2_10', 'W2P_2_11', 'W2P_3_0', 'W2P_3_1', 'W2P_3_2', 'W2P_3_3', 'W2P_3_4', 'W2P_3_5', 'W2P_3_6', 'W2P_3_7', 'W2P_3_8', 'W2P_3_9', 'W2P_3_10', 'W2P_3_11', 'W2P_4_0', 'W2P_4_1', 'W2P_4_2', 'W2P_4_3', 'W2P_4_4', 'W2P_4_5', 'W2P_4_6', 'W2P_4_7', 'W2P_4_8', 'W2P_4_9', 'W2P_4_10', 'W2P_4_11', 'W2P_5_0', 'W2P_5_1', 'W2P_5_2', 'W2P_5_3', 'W2P_5_4', 'W2P_5_5', 'W2P_5_6', 'W2P_5_7', 'W2P_5_8', 'W2P_5_9', 'W2P_5_10', 'W2P_5_11', 'W2P_6_0', 'W2P_6_1', 'W2P_6_2', 'W2P_6_3', 'W2P_6_4', 'W2P_6_5', 'W2P_6_6', 'W2P_6_7', 'W2P_6_8', 'W2P_6_9', 'W2P_6_10', 'W2P_6_11', 'W2P_7_0', 'W2P_7_1', 'W2P_7_2', 'W2P_7_3', 'W2P_7_4', 'W2P_7_5', 'W2P_7_6', 'W2P_7_7', 'W2P_7_8', 'W2P_7_9', 'W2P_7_10', 'W2P_7_11', 'W2P_8_0', 'W2P_8_1', 'W2P_8_2', 'W2P_8_3', 'W2P_8_4', 'W2P_8_5', 'W2P_8_6', 'W2P_8_7', 'W2P_8_8', 'W2P_8_9', 'W2P_8_10', 'W2P_8_11', 'W2P_9_0', 'W2P_9_1', 'W2P_9_2', 'W2P_9_3', 'W2P_9_4', 'W2P_9_5', 'W2P_9_6', 'W2P_9_7', 'W2P_9_8', 'W2P_9_9', 'W2P_9_10', 'W2P_9_11', 'W2P_10_0', 'W2P_10_1', 'W2P_10_2', 'W2P_10_3', 'W2P_10_4', 'W2P_10_5', 'W2P_10_6', 'W2P_10_7', 'W2P_10_8', 'W2P_10_9', 'W2P_10_10', 'W2P_10_11', 'W2P_11_0', 'W2P_11_1', 'W2P_11_2', 'W2P_11_3', 'W2P_11_4', 'W2P_11_5', 'W2P_11_6', 'W2P_11_7', 'W2P_11_8', 'W2P_11_9', 'W2P_11_10', 'W2P_11_11', 'B2P_0', 'B2P_1', 'B2P_2', 'B2P_3', 'B2P_4', 'B2P_5', 'B2P_6', 'B2P_7', 'B2P_8', 'B2P_9', 'B2P_10', 'B2P_11', 'OWP_0', 'OWP_1', 'OWP_2', 'OWP_3', 'OWP_4', 'OWP_5', 'OWP_6', 'OWP_7', 'OWP_8', 'OWP_9', 'OWP_10', 'OWP_11']

    @triton.jit
    def _r6_pk2(x, BLOCK: tl.constexpr):
        lo, hi = tl.split(tl.reshape(x, (BLOCK // 2, 2)))
        # (cvt.rn.f16x2.f32 is SM80+; on SM75 two scalar cvts + a register pack)
        return tl.inline_asm_elementwise(
            "{ .reg .b16 l, h; cvt.rn.f16.f32 l, $1; cvt.rn.f16.f32 h, $2; mov.b32 $0, {l, h}; }",
            "=r,f,f", [lo, hi], dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit
    def _r6_unpk2(p, BLOCK: tl.constexpr):
        lo, hi = tl.inline_asm_elementwise(
            "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.f32.f16 $0, l; cvt.f32.f16 $1, h; }",
            "=f,=f,r", [p], dtype=(tl.float32, tl.float32), is_pure=True, pack=1)
        return tl.reshape(tl.join(lo, hi), (BLOCK,))

    @triton.jit
    def _r6_hfma(a, b, c):
        return tl.inline_asm_elementwise("fma.rn.f16x2 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c],
                                         dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit
    def _r6_hmul(a, b):
        return tl.inline_asm_elementwise("mul.rn.f16x2 $0, $1, $2;", "=r,r,r", [a, b],
                                         dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit
    def _r6_hsilu(x):
        # silu(x) = x * (0.5 * tanh(x / 2) + 0.5), all in f16x2
        return tl.inline_asm_elementwise(
            "{ .reg .b32 t, c; mov.b32 c, 0x38003800; mul.rn.f16x2 t, $1, c; tanh.approx.f16x2 t, t; "
            "fma.rn.f16x2 t, t, c, c; mul.rn.f16x2 $0, $1, t; }",
            "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit(do_not_specialize=_R6_P2H_PACKED_NAMES)
    def _triton_r6_flat_pass2_cwh_kernel(
        block_tid_ptr, block_loc_ptr, block_flt_ptr, tensor_n_ptr,
    w_ptrs_ptr, g_ptrs_ptr, u_ptrs_ptr,
    flat_m1_ptr, flat_m2_ptr, flat_v_ptr,
    flat_pdw_ptr, flat_dema_ptr,
    cos_stats_ptr,
    gamma_all_ptr, beta_all_ptr,
    g_base_all_ptr, g_wd_all_ptr, step_mult_all_ptr, c_gate_all_ptr,
    lr_2d_ptr, lr_1d_ptr, shape_scales_ptr,
    inv_g_all_ptr, w_rms_all_ptr, inv_u_all_ptr,
    inv_bc1_ptr, inv_bc2_ptr, inv_bcv_ptr,
    rs_ptrs_ptr, ncols_ptr,
        W1P_0_0, W1P_0_1, W1P_0_2, W1P_0_3, W1P_0_4, W1P_0_5, W1P_0_6, W1P_0_7, W1P_1_0, W1P_1_1, W1P_1_2, W1P_1_3,
        W1P_1_4, W1P_1_5, W1P_1_6, W1P_1_7, W1P_2_0, W1P_2_1, W1P_2_2, W1P_2_3, W1P_2_4, W1P_2_5, W1P_2_6, W1P_2_7,
        W1P_3_0, W1P_3_1, W1P_3_2, W1P_3_3, W1P_3_4, W1P_3_5, W1P_3_6, W1P_3_7, W1P_4_0, W1P_4_1, W1P_4_2, W1P_4_3,
        W1P_4_4, W1P_4_5, W1P_4_6, W1P_4_7, W1P_5_0, W1P_5_1, W1P_5_2, W1P_5_3, W1P_5_4, W1P_5_5, W1P_5_6, W1P_5_7,
        W1P_6_0, W1P_6_1, W1P_6_2, W1P_6_3, W1P_6_4, W1P_6_5, W1P_6_6, W1P_6_7, W1P_7_0, W1P_7_1, W1P_7_2, W1P_7_3,
        W1P_7_4, W1P_7_5, W1P_7_6, W1P_7_7, W1P_8_0, W1P_8_1, W1P_8_2, W1P_8_3, W1P_8_4, W1P_8_5, W1P_8_6, W1P_8_7,
        W1P_9_0, W1P_9_1, W1P_9_2, W1P_9_3, W1P_9_4, W1P_9_5, W1P_9_6, W1P_9_7, W1P_10_0, W1P_10_1, W1P_10_2, W1P_10_3,
        W1P_10_4, W1P_10_5, W1P_10_6, W1P_10_7, W1P_11_0, W1P_11_1, W1P_11_2, W1P_11_3, W1P_11_4, W1P_11_5, W1P_11_6, W1P_11_7,
        B1P_0, B1P_1, B1P_2, B1P_3, B1P_4, B1P_5, B1P_6, B1P_7, B1P_8, B1P_9, B1P_10, B1P_11,
        W2P_0_0, W2P_0_1, W2P_0_2, W2P_0_3, W2P_0_4, W2P_0_5, W2P_0_6, W2P_0_7, W2P_0_8, W2P_0_9, W2P_0_10, W2P_0_11,
        W2P_1_0, W2P_1_1, W2P_1_2, W2P_1_3, W2P_1_4, W2P_1_5, W2P_1_6, W2P_1_7, W2P_1_8, W2P_1_9, W2P_1_10, W2P_1_11,
        W2P_2_0, W2P_2_1, W2P_2_2, W2P_2_3, W2P_2_4, W2P_2_5, W2P_2_6, W2P_2_7, W2P_2_8, W2P_2_9, W2P_2_10, W2P_2_11,
        W2P_3_0, W2P_3_1, W2P_3_2, W2P_3_3, W2P_3_4, W2P_3_5, W2P_3_6, W2P_3_7, W2P_3_8, W2P_3_9, W2P_3_10, W2P_3_11,
        W2P_4_0, W2P_4_1, W2P_4_2, W2P_4_3, W2P_4_4, W2P_4_5, W2P_4_6, W2P_4_7, W2P_4_8, W2P_4_9, W2P_4_10, W2P_4_11,
        W2P_5_0, W2P_5_1, W2P_5_2, W2P_5_3, W2P_5_4, W2P_5_5, W2P_5_6, W2P_5_7, W2P_5_8, W2P_5_9, W2P_5_10, W2P_5_11,
        W2P_6_0, W2P_6_1, W2P_6_2, W2P_6_3, W2P_6_4, W2P_6_5, W2P_6_6, W2P_6_7, W2P_6_8, W2P_6_9, W2P_6_10, W2P_6_11,
        W2P_7_0, W2P_7_1, W2P_7_2, W2P_7_3, W2P_7_4, W2P_7_5, W2P_7_6, W2P_7_7, W2P_7_8, W2P_7_9, W2P_7_10, W2P_7_11,
        W2P_8_0, W2P_8_1, W2P_8_2, W2P_8_3, W2P_8_4, W2P_8_5, W2P_8_6, W2P_8_7, W2P_8_8, W2P_8_9, W2P_8_10, W2P_8_11,
        W2P_9_0, W2P_9_1, W2P_9_2, W2P_9_3, W2P_9_4, W2P_9_5, W2P_9_6, W2P_9_7, W2P_9_8, W2P_9_9, W2P_9_10, W2P_9_11,
        W2P_10_0, W2P_10_1, W2P_10_2, W2P_10_3, W2P_10_4, W2P_10_5, W2P_10_6, W2P_10_7, W2P_10_8, W2P_10_9, W2P_10_10, W2P_10_11,
        W2P_11_0, W2P_11_1, W2P_11_2, W2P_11_3, W2P_11_4, W2P_11_5, W2P_11_6, W2P_11_7, W2P_11_8, W2P_11_9, W2P_11_10, W2P_11_11,
        B2P_0, B2P_1, B2P_2, B2P_3, B2P_4, B2P_5, B2P_6, B2P_7, B2P_8, B2P_9, B2P_10, B2P_11,
        OWP_0, OWP_1, OWP_2, OWP_3, OWP_4, OWP_5, OWP_6, OWP_7, OWP_8, OWP_9, OWP_10, OWP_11,
        OB,
        HAS_PREV: tl.constexpr,
    STATE_FP16: tl.constexpr,
    U_FP16: tl.constexpr,
    W_BF16: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    SCALE_CORR: tl.constexpr,
    BLOCK: tl.constexpr,
    FAST_ACT: tl.constexpr = False,
    ROW_SCALE: tl.constexpr = False,
    ):
        """R6-opt Pass-2: identical math/op order to `_triton_r6_flat_pass2_kernel`, but the 277
        Micro-MLP weights arrive as scalar kernel arguments (constant bank, free FMA operand) instead
        of ~300 per-thread scalar global loads. Micro-MLP in packed half2 (HFMA2). GENERATED by r6_opt_gen_p2h.py - do not hand-edit."""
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

        w_base = w_addr.to(tl.pointer_type(tl.bfloat16)) if W_BF16 else w_addr.to(tl.pointer_type(tl.float32))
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
        out_b = OB

        w = tl.load(w_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(flat_m1_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bc1
        m2 = tl.load(flat_m2_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bc2
        v = tl.load(flat_v_ptr + flt_offs, mask=mask, other=0.0).to(tl.float32) * inv_bcv
        rms = tl.sqrt(v + 1e-12)
        adam_dir = tl.minimum(tl.maximum(m1 / (rms + 1e-6), -5.0), 5.0)

        if u_addr != 0:
            inv_u = tl.load(inv_u_all_ptr + tid)
            u_base = u_addr.to(tl.pointer_type(tl.float16)) if U_FP16 else u_addr.to(tl.pointer_type(tl.bfloat16))
            u_raw = tl.load(u_base + loc_offs, mask=mask, other=0.0).to(tl.float32)
            if ROW_SCALE:
                # R6-opt: NorMuon row scale applied here in FP32 (no separate U*scale pass)
                rs_base = tl.load(rs_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
                nc = tl.load(ncols_ptr + tid)
                u_raw = u_raw * tl.load(rs_base + loc_offs // nc, mask=mask, other=0.0)
            u_f = tl.minimum(tl.maximum(u_raw * inv_u, -5.0), 5.0)
            base_dir = u_raw
            base_lr = tl.load(lr_2d_ptr)
            corr_scale = (1.0 / tl.maximum(inv_u, 1e-6)) if SCALE_CORR else 1.0
        else:
            u_f = adam_dir
            base_dir = adam_dir
            base_lr = tl.load(lr_1d_ptr)
            corr_scale = 1.0

        gs = g * inv_g
        m1s = m1 * inv_g
        m2s = m2 * inv_g
        f0 = _r6_log(gs + tl.sqrt(gs * gs + 1.0), FAST_ACT)
        f1 = _r6_log(m1s + tl.sqrt(m1s * m1s + 1.0), FAST_ACT)
        f2 = _r6_log(m2s + tl.sqrt(m2s * m2s + 1.0), FAST_ACT)
        f3 = tl.minimum(tl.maximum(_r6_log(rms * inv_g + 1e-4, FAST_ACT) * (0.4342944819 / 3.0), -2.0), 2.0)
        f4 = adam_dir
        f5 = tl.minimum(tl.maximum(w / (w_rms + 1e-6), -5.0), 5.0)
        t_in = tl.minimum(tl.maximum(gs * 5.0, -10.0), 10.0)
        f6 = _r6_tanh(t_in, FAST_ACT)
        f7 = u_f

        gamma_ptr = gamma_all_ptr + tid * 12
        beta_ptr = beta_all_ptr + tid * 12
        f0p = _r6_pk2(f0, BLOCK)
        f1p = _r6_pk2(f1, BLOCK)
        f2p = _r6_pk2(f2, BLOCK)
        f3p = _r6_pk2(f3, BLOCK)
        f4p = _r6_pk2(f4, BLOCK)
        f5p = _r6_pk2(f5, BLOCK)
        f6p = _r6_pk2(f6, BLOCK)
        f7p = _r6_pk2(f7, BLOCK)
        a0 = _r6_hfma(W1P_0_0, f0p, B1P_0)
        a0 = _r6_hfma(W1P_0_1, f1p, a0)
        a0 = _r6_hfma(W1P_0_2, f2p, a0)
        a0 = _r6_hfma(W1P_0_3, f3p, a0)
        a0 = _r6_hfma(W1P_0_4, f4p, a0)
        a0 = _r6_hfma(W1P_0_5, f5p, a0)
        a0 = _r6_hfma(W1P_0_6, f6p, a0)
        a0 = _r6_hfma(W1P_0_7, f7p, a0)
        a0 = _r6_hfma(a0, tl.load(gamma_ptr + 0), tl.load(beta_ptr + 0))   # packed int32 gamma/beta
        h0 = _r6_hsilu(a0)
        a1 = _r6_hfma(W1P_1_0, f0p, B1P_1)
        a1 = _r6_hfma(W1P_1_1, f1p, a1)
        a1 = _r6_hfma(W1P_1_2, f2p, a1)
        a1 = _r6_hfma(W1P_1_3, f3p, a1)
        a1 = _r6_hfma(W1P_1_4, f4p, a1)
        a1 = _r6_hfma(W1P_1_5, f5p, a1)
        a1 = _r6_hfma(W1P_1_6, f6p, a1)
        a1 = _r6_hfma(W1P_1_7, f7p, a1)
        a1 = _r6_hfma(a1, tl.load(gamma_ptr + 1), tl.load(beta_ptr + 1))   # packed int32 gamma/beta
        h1 = _r6_hsilu(a1)
        a2 = _r6_hfma(W1P_2_0, f0p, B1P_2)
        a2 = _r6_hfma(W1P_2_1, f1p, a2)
        a2 = _r6_hfma(W1P_2_2, f2p, a2)
        a2 = _r6_hfma(W1P_2_3, f3p, a2)
        a2 = _r6_hfma(W1P_2_4, f4p, a2)
        a2 = _r6_hfma(W1P_2_5, f5p, a2)
        a2 = _r6_hfma(W1P_2_6, f6p, a2)
        a2 = _r6_hfma(W1P_2_7, f7p, a2)
        a2 = _r6_hfma(a2, tl.load(gamma_ptr + 2), tl.load(beta_ptr + 2))   # packed int32 gamma/beta
        h2 = _r6_hsilu(a2)
        a3 = _r6_hfma(W1P_3_0, f0p, B1P_3)
        a3 = _r6_hfma(W1P_3_1, f1p, a3)
        a3 = _r6_hfma(W1P_3_2, f2p, a3)
        a3 = _r6_hfma(W1P_3_3, f3p, a3)
        a3 = _r6_hfma(W1P_3_4, f4p, a3)
        a3 = _r6_hfma(W1P_3_5, f5p, a3)
        a3 = _r6_hfma(W1P_3_6, f6p, a3)
        a3 = _r6_hfma(W1P_3_7, f7p, a3)
        a3 = _r6_hfma(a3, tl.load(gamma_ptr + 3), tl.load(beta_ptr + 3))   # packed int32 gamma/beta
        h3 = _r6_hsilu(a3)
        a4 = _r6_hfma(W1P_4_0, f0p, B1P_4)
        a4 = _r6_hfma(W1P_4_1, f1p, a4)
        a4 = _r6_hfma(W1P_4_2, f2p, a4)
        a4 = _r6_hfma(W1P_4_3, f3p, a4)
        a4 = _r6_hfma(W1P_4_4, f4p, a4)
        a4 = _r6_hfma(W1P_4_5, f5p, a4)
        a4 = _r6_hfma(W1P_4_6, f6p, a4)
        a4 = _r6_hfma(W1P_4_7, f7p, a4)
        a4 = _r6_hfma(a4, tl.load(gamma_ptr + 4), tl.load(beta_ptr + 4))   # packed int32 gamma/beta
        h4 = _r6_hsilu(a4)
        a5 = _r6_hfma(W1P_5_0, f0p, B1P_5)
        a5 = _r6_hfma(W1P_5_1, f1p, a5)
        a5 = _r6_hfma(W1P_5_2, f2p, a5)
        a5 = _r6_hfma(W1P_5_3, f3p, a5)
        a5 = _r6_hfma(W1P_5_4, f4p, a5)
        a5 = _r6_hfma(W1P_5_5, f5p, a5)
        a5 = _r6_hfma(W1P_5_6, f6p, a5)
        a5 = _r6_hfma(W1P_5_7, f7p, a5)
        a5 = _r6_hfma(a5, tl.load(gamma_ptr + 5), tl.load(beta_ptr + 5))   # packed int32 gamma/beta
        h5 = _r6_hsilu(a5)
        a6 = _r6_hfma(W1P_6_0, f0p, B1P_6)
        a6 = _r6_hfma(W1P_6_1, f1p, a6)
        a6 = _r6_hfma(W1P_6_2, f2p, a6)
        a6 = _r6_hfma(W1P_6_3, f3p, a6)
        a6 = _r6_hfma(W1P_6_4, f4p, a6)
        a6 = _r6_hfma(W1P_6_5, f5p, a6)
        a6 = _r6_hfma(W1P_6_6, f6p, a6)
        a6 = _r6_hfma(W1P_6_7, f7p, a6)
        a6 = _r6_hfma(a6, tl.load(gamma_ptr + 6), tl.load(beta_ptr + 6))   # packed int32 gamma/beta
        h6 = _r6_hsilu(a6)
        a7 = _r6_hfma(W1P_7_0, f0p, B1P_7)
        a7 = _r6_hfma(W1P_7_1, f1p, a7)
        a7 = _r6_hfma(W1P_7_2, f2p, a7)
        a7 = _r6_hfma(W1P_7_3, f3p, a7)
        a7 = _r6_hfma(W1P_7_4, f4p, a7)
        a7 = _r6_hfma(W1P_7_5, f5p, a7)
        a7 = _r6_hfma(W1P_7_6, f6p, a7)
        a7 = _r6_hfma(W1P_7_7, f7p, a7)
        a7 = _r6_hfma(a7, tl.load(gamma_ptr + 7), tl.load(beta_ptr + 7))   # packed int32 gamma/beta
        h7 = _r6_hsilu(a7)
        a8 = _r6_hfma(W1P_8_0, f0p, B1P_8)
        a8 = _r6_hfma(W1P_8_1, f1p, a8)
        a8 = _r6_hfma(W1P_8_2, f2p, a8)
        a8 = _r6_hfma(W1P_8_3, f3p, a8)
        a8 = _r6_hfma(W1P_8_4, f4p, a8)
        a8 = _r6_hfma(W1P_8_5, f5p, a8)
        a8 = _r6_hfma(W1P_8_6, f6p, a8)
        a8 = _r6_hfma(W1P_8_7, f7p, a8)
        a8 = _r6_hfma(a8, tl.load(gamma_ptr + 8), tl.load(beta_ptr + 8))   # packed int32 gamma/beta
        h8 = _r6_hsilu(a8)
        a9 = _r6_hfma(W1P_9_0, f0p, B1P_9)
        a9 = _r6_hfma(W1P_9_1, f1p, a9)
        a9 = _r6_hfma(W1P_9_2, f2p, a9)
        a9 = _r6_hfma(W1P_9_3, f3p, a9)
        a9 = _r6_hfma(W1P_9_4, f4p, a9)
        a9 = _r6_hfma(W1P_9_5, f5p, a9)
        a9 = _r6_hfma(W1P_9_6, f6p, a9)
        a9 = _r6_hfma(W1P_9_7, f7p, a9)
        a9 = _r6_hfma(a9, tl.load(gamma_ptr + 9), tl.load(beta_ptr + 9))   # packed int32 gamma/beta
        h9 = _r6_hsilu(a9)
        a10 = _r6_hfma(W1P_10_0, f0p, B1P_10)
        a10 = _r6_hfma(W1P_10_1, f1p, a10)
        a10 = _r6_hfma(W1P_10_2, f2p, a10)
        a10 = _r6_hfma(W1P_10_3, f3p, a10)
        a10 = _r6_hfma(W1P_10_4, f4p, a10)
        a10 = _r6_hfma(W1P_10_5, f5p, a10)
        a10 = _r6_hfma(W1P_10_6, f6p, a10)
        a10 = _r6_hfma(W1P_10_7, f7p, a10)
        a10 = _r6_hfma(a10, tl.load(gamma_ptr + 10), tl.load(beta_ptr + 10))   # packed int32 gamma/beta
        h10 = _r6_hsilu(a10)
        a11 = _r6_hfma(W1P_11_0, f0p, B1P_11)
        a11 = _r6_hfma(W1P_11_1, f1p, a11)
        a11 = _r6_hfma(W1P_11_2, f2p, a11)
        a11 = _r6_hfma(W1P_11_3, f3p, a11)
        a11 = _r6_hfma(W1P_11_4, f4p, a11)
        a11 = _r6_hfma(W1P_11_5, f5p, a11)
        a11 = _r6_hfma(W1P_11_6, f6p, a11)
        a11 = _r6_hfma(W1P_11_7, f7p, a11)
        a11 = _r6_hfma(a11, tl.load(gamma_ptr + 11), tl.load(beta_ptr + 11))   # packed int32 gamma/beta
        h11 = _r6_hsilu(a11)
        z0 = _r6_hfma(1006648320, h0, B2P_0)
        z0 = _r6_hfma(W2P_0_0, h0, z0)
        z0 = _r6_hfma(W2P_0_1, h1, z0)
        z0 = _r6_hfma(W2P_0_2, h2, z0)
        z0 = _r6_hfma(W2P_0_3, h3, z0)
        z0 = _r6_hfma(W2P_0_4, h4, z0)
        z0 = _r6_hfma(W2P_0_5, h5, z0)
        z0 = _r6_hfma(W2P_0_6, h6, z0)
        z0 = _r6_hfma(W2P_0_7, h7, z0)
        z0 = _r6_hfma(W2P_0_8, h8, z0)
        z0 = _r6_hfma(W2P_0_9, h9, z0)
        z0 = _r6_hfma(W2P_0_10, h10, z0)
        z0 = _r6_hfma(W2P_0_11, h11, z0)
        s0 = _r6_hsilu(z0)
        cp = _r6_hmul(OWP_0, s0)
        z1 = _r6_hfma(1006648320, h1, B2P_1)
        z1 = _r6_hfma(W2P_1_0, h0, z1)
        z1 = _r6_hfma(W2P_1_1, h1, z1)
        z1 = _r6_hfma(W2P_1_2, h2, z1)
        z1 = _r6_hfma(W2P_1_3, h3, z1)
        z1 = _r6_hfma(W2P_1_4, h4, z1)
        z1 = _r6_hfma(W2P_1_5, h5, z1)
        z1 = _r6_hfma(W2P_1_6, h6, z1)
        z1 = _r6_hfma(W2P_1_7, h7, z1)
        z1 = _r6_hfma(W2P_1_8, h8, z1)
        z1 = _r6_hfma(W2P_1_9, h9, z1)
        z1 = _r6_hfma(W2P_1_10, h10, z1)
        z1 = _r6_hfma(W2P_1_11, h11, z1)
        s1 = _r6_hsilu(z1)
        cp = _r6_hfma(OWP_1, s1, cp)
        z2 = _r6_hfma(1006648320, h2, B2P_2)
        z2 = _r6_hfma(W2P_2_0, h0, z2)
        z2 = _r6_hfma(W2P_2_1, h1, z2)
        z2 = _r6_hfma(W2P_2_2, h2, z2)
        z2 = _r6_hfma(W2P_2_3, h3, z2)
        z2 = _r6_hfma(W2P_2_4, h4, z2)
        z2 = _r6_hfma(W2P_2_5, h5, z2)
        z2 = _r6_hfma(W2P_2_6, h6, z2)
        z2 = _r6_hfma(W2P_2_7, h7, z2)
        z2 = _r6_hfma(W2P_2_8, h8, z2)
        z2 = _r6_hfma(W2P_2_9, h9, z2)
        z2 = _r6_hfma(W2P_2_10, h10, z2)
        z2 = _r6_hfma(W2P_2_11, h11, z2)
        s2 = _r6_hsilu(z2)
        cp = _r6_hfma(OWP_2, s2, cp)
        z3 = _r6_hfma(1006648320, h3, B2P_3)
        z3 = _r6_hfma(W2P_3_0, h0, z3)
        z3 = _r6_hfma(W2P_3_1, h1, z3)
        z3 = _r6_hfma(W2P_3_2, h2, z3)
        z3 = _r6_hfma(W2P_3_3, h3, z3)
        z3 = _r6_hfma(W2P_3_4, h4, z3)
        z3 = _r6_hfma(W2P_3_5, h5, z3)
        z3 = _r6_hfma(W2P_3_6, h6, z3)
        z3 = _r6_hfma(W2P_3_7, h7, z3)
        z3 = _r6_hfma(W2P_3_8, h8, z3)
        z3 = _r6_hfma(W2P_3_9, h9, z3)
        z3 = _r6_hfma(W2P_3_10, h10, z3)
        z3 = _r6_hfma(W2P_3_11, h11, z3)
        s3 = _r6_hsilu(z3)
        cp = _r6_hfma(OWP_3, s3, cp)
        z4 = _r6_hfma(1006648320, h4, B2P_4)
        z4 = _r6_hfma(W2P_4_0, h0, z4)
        z4 = _r6_hfma(W2P_4_1, h1, z4)
        z4 = _r6_hfma(W2P_4_2, h2, z4)
        z4 = _r6_hfma(W2P_4_3, h3, z4)
        z4 = _r6_hfma(W2P_4_4, h4, z4)
        z4 = _r6_hfma(W2P_4_5, h5, z4)
        z4 = _r6_hfma(W2P_4_6, h6, z4)
        z4 = _r6_hfma(W2P_4_7, h7, z4)
        z4 = _r6_hfma(W2P_4_8, h8, z4)
        z4 = _r6_hfma(W2P_4_9, h9, z4)
        z4 = _r6_hfma(W2P_4_10, h10, z4)
        z4 = _r6_hfma(W2P_4_11, h11, z4)
        s4 = _r6_hsilu(z4)
        cp = _r6_hfma(OWP_4, s4, cp)
        z5 = _r6_hfma(1006648320, h5, B2P_5)
        z5 = _r6_hfma(W2P_5_0, h0, z5)
        z5 = _r6_hfma(W2P_5_1, h1, z5)
        z5 = _r6_hfma(W2P_5_2, h2, z5)
        z5 = _r6_hfma(W2P_5_3, h3, z5)
        z5 = _r6_hfma(W2P_5_4, h4, z5)
        z5 = _r6_hfma(W2P_5_5, h5, z5)
        z5 = _r6_hfma(W2P_5_6, h6, z5)
        z5 = _r6_hfma(W2P_5_7, h7, z5)
        z5 = _r6_hfma(W2P_5_8, h8, z5)
        z5 = _r6_hfma(W2P_5_9, h9, z5)
        z5 = _r6_hfma(W2P_5_10, h10, z5)
        z5 = _r6_hfma(W2P_5_11, h11, z5)
        s5 = _r6_hsilu(z5)
        cp = _r6_hfma(OWP_5, s5, cp)
        z6 = _r6_hfma(1006648320, h6, B2P_6)
        z6 = _r6_hfma(W2P_6_0, h0, z6)
        z6 = _r6_hfma(W2P_6_1, h1, z6)
        z6 = _r6_hfma(W2P_6_2, h2, z6)
        z6 = _r6_hfma(W2P_6_3, h3, z6)
        z6 = _r6_hfma(W2P_6_4, h4, z6)
        z6 = _r6_hfma(W2P_6_5, h5, z6)
        z6 = _r6_hfma(W2P_6_6, h6, z6)
        z6 = _r6_hfma(W2P_6_7, h7, z6)
        z6 = _r6_hfma(W2P_6_8, h8, z6)
        z6 = _r6_hfma(W2P_6_9, h9, z6)
        z6 = _r6_hfma(W2P_6_10, h10, z6)
        z6 = _r6_hfma(W2P_6_11, h11, z6)
        s6 = _r6_hsilu(z6)
        cp = _r6_hfma(OWP_6, s6, cp)
        z7 = _r6_hfma(1006648320, h7, B2P_7)
        z7 = _r6_hfma(W2P_7_0, h0, z7)
        z7 = _r6_hfma(W2P_7_1, h1, z7)
        z7 = _r6_hfma(W2P_7_2, h2, z7)
        z7 = _r6_hfma(W2P_7_3, h3, z7)
        z7 = _r6_hfma(W2P_7_4, h4, z7)
        z7 = _r6_hfma(W2P_7_5, h5, z7)
        z7 = _r6_hfma(W2P_7_6, h6, z7)
        z7 = _r6_hfma(W2P_7_7, h7, z7)
        z7 = _r6_hfma(W2P_7_8, h8, z7)
        z7 = _r6_hfma(W2P_7_9, h9, z7)
        z7 = _r6_hfma(W2P_7_10, h10, z7)
        z7 = _r6_hfma(W2P_7_11, h11, z7)
        s7 = _r6_hsilu(z7)
        cp = _r6_hfma(OWP_7, s7, cp)
        z8 = _r6_hfma(1006648320, h8, B2P_8)
        z8 = _r6_hfma(W2P_8_0, h0, z8)
        z8 = _r6_hfma(W2P_8_1, h1, z8)
        z8 = _r6_hfma(W2P_8_2, h2, z8)
        z8 = _r6_hfma(W2P_8_3, h3, z8)
        z8 = _r6_hfma(W2P_8_4, h4, z8)
        z8 = _r6_hfma(W2P_8_5, h5, z8)
        z8 = _r6_hfma(W2P_8_6, h6, z8)
        z8 = _r6_hfma(W2P_8_7, h7, z8)
        z8 = _r6_hfma(W2P_8_8, h8, z8)
        z8 = _r6_hfma(W2P_8_9, h9, z8)
        z8 = _r6_hfma(W2P_8_10, h10, z8)
        z8 = _r6_hfma(W2P_8_11, h11, z8)
        s8 = _r6_hsilu(z8)
        cp = _r6_hfma(OWP_8, s8, cp)
        z9 = _r6_hfma(1006648320, h9, B2P_9)
        z9 = _r6_hfma(W2P_9_0, h0, z9)
        z9 = _r6_hfma(W2P_9_1, h1, z9)
        z9 = _r6_hfma(W2P_9_2, h2, z9)
        z9 = _r6_hfma(W2P_9_3, h3, z9)
        z9 = _r6_hfma(W2P_9_4, h4, z9)
        z9 = _r6_hfma(W2P_9_5, h5, z9)
        z9 = _r6_hfma(W2P_9_6, h6, z9)
        z9 = _r6_hfma(W2P_9_7, h7, z9)
        z9 = _r6_hfma(W2P_9_8, h8, z9)
        z9 = _r6_hfma(W2P_9_9, h9, z9)
        z9 = _r6_hfma(W2P_9_10, h10, z9)
        z9 = _r6_hfma(W2P_9_11, h11, z9)
        s9 = _r6_hsilu(z9)
        cp = _r6_hfma(OWP_9, s9, cp)
        z10 = _r6_hfma(1006648320, h10, B2P_10)
        z10 = _r6_hfma(W2P_10_0, h0, z10)
        z10 = _r6_hfma(W2P_10_1, h1, z10)
        z10 = _r6_hfma(W2P_10_2, h2, z10)
        z10 = _r6_hfma(W2P_10_3, h3, z10)
        z10 = _r6_hfma(W2P_10_4, h4, z10)
        z10 = _r6_hfma(W2P_10_5, h5, z10)
        z10 = _r6_hfma(W2P_10_6, h6, z10)
        z10 = _r6_hfma(W2P_10_7, h7, z10)
        z10 = _r6_hfma(W2P_10_8, h8, z10)
        z10 = _r6_hfma(W2P_10_9, h9, z10)
        z10 = _r6_hfma(W2P_10_10, h10, z10)
        z10 = _r6_hfma(W2P_10_11, h11, z10)
        s10 = _r6_hsilu(z10)
        cp = _r6_hfma(OWP_10, s10, cp)
        z11 = _r6_hfma(1006648320, h11, B2P_11)
        z11 = _r6_hfma(W2P_11_0, h0, z11)
        z11 = _r6_hfma(W2P_11_1, h1, z11)
        z11 = _r6_hfma(W2P_11_2, h2, z11)
        z11 = _r6_hfma(W2P_11_3, h3, z11)
        z11 = _r6_hfma(W2P_11_4, h4, z11)
        z11 = _r6_hfma(W2P_11_5, h5, z11)
        z11 = _r6_hfma(W2P_11_6, h6, z11)
        z11 = _r6_hfma(W2P_11_7, h7, z11)
        z11 = _r6_hfma(W2P_11_8, h8, z11)
        z11 = _r6_hfma(W2P_11_9, h9, z11)
        z11 = _r6_hfma(W2P_11_10, h10, z11)
        z11 = _r6_hfma(W2P_11_11, h11, z11)
        s11 = _r6_hsilu(z11)
        cp = _r6_hfma(OWP_11, s11, cp)
        corr = out_b + _r6_unpk2(cp, BLOCK)
        if SCALE_CORR:
            # Scale-invariant residual: prevents O(1) rank-1 DC shift from dominating wide Polar-Express matrices!
            corr_eff = (corr - out_b) if (u_addr != 0) else corr
            direction = g_b * base_dir + 0.15 * corr_scale * corr_eff
        else:
            direction = g_b * base_dir + 0.25 * corr
        if USE_CAUTIOUS:
            c_gate = tl.load(c_gate_all_ptr + tid)
            # Soft Cautious mask: preserves sign agreement (g * direction > 0), damps opposing coords
            c_mask = tl.where(g * direction > 0.0, 1.0, 1.0 - c_gate)
            direction = direction * c_mask

        dw = -base_lr * shape_scale * step_mult * direction - g_wd * base_lr * w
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
        else:
            new_dema = dw

        if STATE_FP16:
            tl.store(flat_dema_ptr + flt_offs, new_dema.to(tl.float16), mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw.to(tl.float16), mask=mask)
        else:
            tl.store(flat_dema_ptr + flt_offs, new_dema, mask=mask)
            tl.store(flat_pdw_ptr + flt_offs, dw, mask=mask)

# ------------------------------------------------------------------------------
# Pass-2 configuration (R6-opt). `R6_P2_BLOCK` is the block size the runtime builds its
# Pass-2 block map with; `triton_r6_flat_pass2(..., block_size=R6_P2_BLOCK)` must be given
# the same value. Calls WITHOUT `block_size` keep the legacy R6 contract (256 FP16 / 512 FP32
# map + original scalar kernel), so external callers are unaffected.
# ------------------------------------------------------------------------------
R6_P2_IMPL = "cwfast"       # "cwfast" (default: cw + HW tanh.approx/lg2.approx, dW rel ~3e-5) | "cw" (bit-exact) | "scalar" (original)
# "cwh" (opt-in): Micro-MLP in packed half2 (HFMA2), ~12% faster Pass-2 on T4 but FP16 cancellation in the
# output layer can reach ~2e-1 relative dW on tensors whose correction terms cancel -> NOT a default.
R6_P2_BLOCK = 512
R6_P2_WARPS = 4
_r6_wcache = {}

# ------------------------------------------------------------------------------
# R6-opt round 2: runtime switches read by `FastLiveNWL2Optimizer` (nwl/nwl2.py).
#   R6_P1_BLOCK / R6_P1_WARPS : Pass-1 block map + launch config (read at optimizer init).
#   R6_U_IN_G    : NorMuon writes U into the G staging buffer (no separate U buffers, -2 B per
#                  2D param of VRAM); Polar Express then iterates in place (read at init).
#   R6_NO_SYNC   : no host sync per step. The only device->host value the step needed was the
#                  global ||dW|| / ||W|| ratio of one loss-tracker feature; it is now computed on
#                  the GPU and written into the feature vector (same formula, FP32).
#   R6_CUDA_GRAPH: capture Pass-1 + Polar Express + stats + controller + Pass-2 + post-stats
#                  in one CUDA graph once the step is in steady state (needs R6_NO_SYNC); any
#                  change of shapes / flags / Micro-MLP weights / editor storage re-captures,
#                  steps with missing 2D grads run eagerly. Read every step.
#   R6_PE_STREAMS: >1 runs the Polar-Express groups round-robin on that many CUDA streams.
# ------------------------------------------------------------------------------
R6_P1_BLOCK = 1024
R6_P1_WARPS = 4
R6_U_IN_G = True
R6_PE_FOLD_A = True          # cuBLAS PE: X' = X (B + aI) via bmm; square matrices in X^T X form
R6_ROW_SCALE_P2 = True       # NorMuon row scale applied in Pass-2 (needs R6_U_IN_G; read at init)
R6_NO_SYNC = True
R6_CUDA_GRAPH = True
R6_PE_STREAMS = 1
R6_GRAPH_MAX_CAPTURES = 4
R6_COMPILE_CTRL = False      # torch.compile the features + controller block (opt-in; first steps compile)


def r6_pass2_legacy_block(state_fp16: bool) -> int:
    return 256 if state_fp16 else 512


def _r6_micro_weight_args(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b):
    """The 277 Micro-MLP scalars in `_triton_r6_flat_pass2_cw_kernel` argument order. Cached on
    (storage pointer, version counter): the D2H `.tolist()` only happens when the editor weights
    were actually modified (never during inference; once per meta-update during training)."""
    ts = (fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
    key = tuple((t.data_ptr(), t._version, tuple(t.shape)) for t in ts)
    v_map = _r6_wcache.setdefault("v_map", {})
    hit = v_map.get(key)
    if hit is not None:
        return hit
    assert tuple(fc1_w.shape) == (12, 8) and tuple(fc2_w.shape) == (12, 12), "cw Pass-2 is generated for 8->12->12->1"
    flat = torch.cat([t.detach().float().reshape(-1) for t in ts]).tolist()
    if len(v_map) >= 16:
        v_map.pop(next(iter(v_map)))
    v_map[key] = flat
    return flat


def _r6_pack_h2(x: torch.Tensor) -> torch.Tensor:
    """FP32 tensor -> int32 tensor holding the FP16 value twice ((h << 16) | h), on device."""
    h = x.to(torch.float16).view(torch.int16).to(torch.int32) & 0xFFFF
    return h | (h << 16)


def _r6_micro_weight_args_h(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b):
    """`cwh` argument list: the 276 MLP weights/biases as packed half2 int32 ((h << 16) | h, signed)
    followed by `out_b` as FP32. Derived from (and cached with) the cw list -> no extra D2H copy."""
    import numpy as np
    flat = _r6_micro_weight_args(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
    h_map = _r6_wcache.setdefault("h_map", {})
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
def triton_r6_flat_pass1(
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
    warps = int(num_warps) if num_warps is not None else (R6_P1_WARPS if block_size is not None else 4)
    _triton_r6_flat_pass1_kernel[(b1_tid.numel(),)](
        b1_tid, b1_loc, b1_flt, t_numels, w_ptrs, g_ptrs, bmm_out_ptrs,
        flat_m1, flat_m2, flat_v, stats_out, inv_bc1_t, inv_bc2_t,
        b1, b2, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16, BLOCK=blk, num_warps=warps,
    )
    return True


@torch.no_grad()
def triton_r6_flat_pass2(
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
    legacy R6 contract applies (256 FP16 / 512 FP32 map, original scalar kernel).
    `row_scale_ptrs` [n_t] int64 (0 = none) + `row_ncols` [n_t] int32: per-tensor FP32 NorMuon row
    scales applied to U inside the kernel (U then holds the raw Polar-Express output)."""
    if not (HAS_TRITON and flat_m1.is_cuda):
        return False
    state_fp16 = (flat_pdw.dtype == torch.float16)
    row_scale = row_scale_ptrs is not None
    rs_p = row_scale_ptrs if row_scale else u_ptrs
    rs_n = row_ncols if row_scale else t_numels
    if block_size is None:
        blk = r6_pass2_legacy_block(state_fp16)
        warps = num_warps or (4 if state_fp16 else 8)
        impl = impl or "scalar"
    else:
        blk = int(block_size)
        warps = num_warps or R6_P2_WARPS
        impl = impl or R6_P2_IMPL
    if impl == "cwh" and not scale_corr:
        impl = "cwfast"   # legacy corr feeds the whole FP16 MLP sum into dW (~3e-3): keep FP32 there
    if impl == "cwh" and tuple(fc1_w.shape) == (12, 8) and tuple(fc2_w.shape) == (12, 12):
        wargs = _r6_micro_weight_args_h(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
        _triton_r6_flat_pass2_cwh_kernel[(b2_tid.numel(),)](
            b2_tid, b2_loc, b2_flt, t_numels, w_ptrs, g_ptrs, u_ptrs,
            flat_m1, flat_m2, flat_v, flat_pdw, flat_dema, cos_stats_out,
            _r6_pack_h2(gamma_all), _r6_pack_h2(beta_all), g_base_all, g_wd_all, step_mult_all, c_gate_all,
            lr_2d, lr_1d, shape_scales, inv_g_all, w_rms_all, inv_u_all,
            inv_bc1_t, inv_bc2_t, inv_bcv_t, rs_p, rs_n,
            *wargs,
            HAS_PREV=has_prev, STATE_FP16=state_fp16, U_FP16=u_fp16, W_BF16=w_bf16,
            USE_CAUTIOUS=use_cautious, SCALE_CORR=scale_corr, BLOCK=blk, FAST_ACT=True,
            ROW_SCALE=row_scale, num_warps=warps,
        )
        return True
    if impl in ("cw", "cwfast") and tuple(fc1_w.shape) == (12, 8) and tuple(fc2_w.shape) == (12, 12):
        wargs = _r6_micro_weight_args(fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b)
        _triton_r6_flat_pass2_cw_kernel[(b2_tid.numel(),)](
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
    _triton_r6_flat_pass2_kernel[(b2_tid.numel(),)](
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
