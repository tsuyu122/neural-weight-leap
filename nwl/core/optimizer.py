"""NWL optimizer runtime (custom kernel flat buffers on CUDA, PyTorch fallback elsewhere) and the `torch.optim.Optimizer` wrapper."""

from collections import defaultdict
import math
import warnings
from typing import Callable, Iterable, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nwl.features import extract_tensor_meta_v4
from nwl.spectral import normuon_direction
from nwl.triton_fused import HAS_TRITON, build_flat_block_map
from nwl.kernel import KERNEL_P2_BLOCK, batched_normuon_group_inplace_custom, custom_flat_pass1, custom_flat_pass2
import nwl.kernel as _kernel
from nwl.core.config import N_GLOBAL_F
from nwl.core.tracker import GlobalLossTracker
from nwl.core.editor import NWLEditor, _make_static_meta, _nesterov_grad, load_nwl_checkpoint


class FastLiveNWLOptimizer:
    def __init__(
        self,
        model: nn.Module,
        editor: NWLEditor,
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
        self.loss_tracker = GlobalLossTracker(total_steps=total_steps)
        self.h_global: Optional[torch.Tensor] = None
        self.h_tensors: Optional[torch.Tensor] = None
        self.global_step = 0
        self._has_prev_step = False

        all_fp32 = len(self.params) > 0 and all(p.dtype == torch.float32 and p.is_contiguous() for p in self.params)
        all_bf16 = len(self.params) > 0 and all(p.dtype == torch.bfloat16 and p.is_contiguous() for p in self.params)
        self._w_bf16 = all_bf16
        self.use_triton = use_triton and HAS_TRITON and (device.type == "cuda") and (all_fp32 or all_bf16)
        if self.use_triton and self.cfg.base_momentum != "ema":
            warnings.warn("The custom kernel only implements base_momentum='ema'; using the PyTorch path.", UserWarning, stacklevel=2)
            self.use_triton = False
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
            self._p2_blk = KERNEL_P2_BLOCK
            self._p1_blk = int(_kernel.KERNEL_P1_BLOCK)
            self._p1_warps = int(_kernel.KERNEL_P1_WARPS)
            self._u_in_g = bool(_kernel.KERNEL_U_IN_G)
            self._row_scale = self._u_in_g and bool(getattr(_kernel, "KERNEL_ROW_SCALE_P2", False))
            self._bmm_rs_bufs = []
            rs_ptrs = [0] * n_t
            rs_ncols = [1] * n_t
            self._b1_tid, self._b1_loc, self._b1_flt, self._t_numels, tot_el = build_flat_block_map(self.params, self._p1_blk, device)
            self._b2_tid, self._b2_loc, self._b2_flt, _, _ = build_flat_block_map(self.params, self._p2_blk, device)
            # kernel-opt: persistent per-step scalars. One device vector [bc1 | bc2 | bcv | global feats]
            # filled by ONE non_blocking H2D copy from a 2-slot pinned ring (event-guarded reuse).
            n_f = 3 * n_t + N_GLOBAL_F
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
                # kernel-opt: U is written back into the G staging buffer (G is dead after Polar Express)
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
            self._step_custom_kernel(loss_val)
        else:
            self._step_pytorch(loss_val)

    # Index of `log_dw_w` (global ||dW|| / ||W||) in GlobalLossTracker's feature vector
    _KERNEL_LOG_DW_W_FEAT = 11

    def _step_custom_kernel(self, loss_val: float):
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
        no_sync = bool(_kernel.KERNEL_NO_SYNC)

        # kernel-opt: 2-slot pinned staging ring -> ONE non_blocking H2D copy of [bc1 | bc2 | bcv | g_feat].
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
        if _kernel.KERNEL_P2_IMPL in ("cw", "cwfast", "cwh"):
            _kernel._ck_micro_weight_args(*self._ck_micro_tensors())   # (re)fill the scalar cache OUTSIDE any capture

        ran = False
        use_graph = (no_sync and bool(_kernel.KERNEL_CUDA_GRAPH) and not self._graph_failed and has_prev
                     and not missing and all(self._bmm_has_v))
        if use_graph:
            key = self._ck_graph_key()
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
                if self._graph_stable >= 2 and self._graph_captures < int(_kernel.KERNEL_GRAPH_MAX_CAPTURES):
                    ran = self._ck_capture_and_replay(key, has_prev)
        if not ran:
            self._ck_body(has_prev, missing, no_sync, loss_val)
        if self._stg_ev[slot] is None:
            self._stg_ev[slot] = torch.cuda.Event()
        self._stg_ev[slot].record()
        self._has_prev_step = True
        self.h_global, self.h_tensors = self._hg_s, self._ht_s

    def _ck_micro_tensors(self):
        return (
            self.editor.micro_fc1.weight.detach().contiguous(),
            self.editor.micro_fc1.bias.detach().contiguous(),
            self.editor.micro_fc2.weight.detach().contiguous(),
            self.editor.micro_fc2.bias.detach().contiguous(),
            self.editor.micro_out.weight.detach().reshape(-1).contiguous(),
            self.editor.micro_out.bias.detach().reshape(-1).contiguous(),
        )

    def _ck_graph_key(self):
        m_key = (
            tuple((t.data_ptr(), t._version, tuple(t.shape)) for t in self._ck_micro_tensors())
            if _kernel.KERNEL_P2_IMPL in ("cw", "cwfast", "cwh") else None
        )
        return (
            m_key,          # Micro-MLP weights are baked into the graph
            tuple(p.data_ptr() for p in self.editor.parameters()),
            self.ns_steps, int(_kernel.KERNEL_PE_STREAMS), _kernel.KERNEL_P2_IMPL, _kernel.KERNEL_P2_WARPS,
            self.cfg.use_cautious, self.cfg.scale_corr, self.cfg.use_spectral_cond, self.editor.training,
            bool(getattr(_kernel, "KERNEL_COMPILE_CTRL", False)),
        )

    def _ck_capture_and_replay(self, key, has_prev) -> bool:
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                self._ck_body(has_prev, {}, True, 0.0)
        except Exception as e:  # pragma: no cover - depends on driver / torch build
            import warnings
            self._graph_failed = True
            warnings.warn(f"custom kernel: CUDA graph capture failed, using eager steps: {e!r}")
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            return False
        self._graph, self._graph_key = g, key
        self._graph_captures += 1
        g.replay()
        return True

    def _ck_pe_group(self, g_idx: int, mk):
        tids = self._bmm_tids_t[g_idx]
        V = self._bmm_v_bufs[g_idx]
        saved_v = [(k, V[k].clone()) for k in mk] if (mk and self._bmm_has_v[g_idx]) else None
        saved_sc = None
        if mk and self._u_in_g:
            # G now holds last step's U for grad-less members (not its stale g_nes): keep their
            # spec_cond / inv_u exactly as the stale-g_nes recomputation would (= unchanged values).
            mk_t = tids[torch.tensor(mk, dtype=torch.long, device=tids.device)]
            saved_sc = (mk_t, self._spec_cond_t[mk_t].clone(), self._inv_u_all[mk_t].clone())
        inv_u_b, cond_b = batched_normuon_group_inplace_custom(
            self._bmm_g_bufs[g_idx], V, self._bmm_u_bufs[g_idx],
            beta2=self.cfg.base_beta2, steps=self.ns_steps, has_row_v=self._bmm_has_v[g_idx], inplace_g=self._u_in_g,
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

    def _ck_body(self, has_prev: bool, missing: dict, no_sync: bool, loss_val: float):
        """Device-side work of one custom kernel step. With `no_sync=True` it performs no host synchronisation
        and only touches persistent buffers, so it can be captured into a CUDA graph."""
        self._p1_stats.zero_()
        inv_bc1_t, inv_bc2_t, inv_bcv_t = self._bc_d[0], self._bc_d[1], self._bc_d[2]
        g_ptrs = self._g_ptrs_d

        # Pass 1: 1 global launch (moments + stats + cautious_count + g_nes pack!)
        custom_flat_pass1(
            self._b1_tid, self._b1_loc, self._b1_flt, self._t_numels,
            self._w_ptrs, g_ptrs, self._bmm_g_ptrs,
            self._flat_m1, self._flat_m2, self._flat_v,
            self._p1_stats, inv_bc1_t, inv_bc2_t,
            self.b1, self.b2, u_fp16=(self._amp_dtype == torch.float16), w_bf16=self._w_bf16,
            block_size=self._p1_blk, num_warps=self._p1_warps,
        )

        g_w_sq = self._p1_stats[:, 0].sum()
        if no_sync:
            # == GlobalLossTracker's log_dw_w: clamp(log10(||dW_prev|| / (||W|| + 1e-8) + 1e-8) / 4, -3, 2)
            g_dw = self._last_g_dw_sq.sqrt()
            ldw = torch.clamp(torch.log10(g_dw / (g_w_sq.sqrt() + 1e-8) + 1e-8) / 4.0, -3.0, 2.0)
            self._gfeat_d[self._KERNEL_LOG_DW_W_FEAT:self._KERNEL_LOG_DW_W_FEAT + 1].copy_(ldw.reshape(1))
            g_feat = self._gfeat_d
        else:
            g_norms = torch.stack([g_w_sq.sqrt(), self._last_g_dw_sq.sqrt()]).tolist()
            g_feat = self.loss_tracker.update_and_get_features(loss_val, g_norms[1], g_norms[0], self.device)

        # Pass 1.5: zero-stack in-place NorMuon + free spectral_cond (optionally multi-stream)
        nst = max(1, int(_kernel.KERNEL_PE_STREAMS))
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
                    self._ck_pe_group(g_idx, missing.get(g_idx))
            for s in side:
                main.wait_stream(s)
        else:
            for g_idx in range(len(self._bmm_groups)):
                self._ck_pe_group(g_idx, missing.get(g_idx))

        if getattr(_kernel, "KERNEL_COMPILE_CTRL", False):
            if getattr(self, "_ctrl_compiled", None) is None:
                self._ctrl_compiled = torch.compile(self._ck_ctrl_block, dynamic=False)
            ctrl_fn = self._ctrl_compiled
        else:
            ctrl_fn = self._ck_ctrl_block
        ctrl, new_hg, new_ht, w_rms_all, inv_g_all, lr_2d, lr_1d = ctrl_fn(g_feat, self._hg_s, self._ht_s)
        self._hg_s.copy_(new_hg)
        self._ht_s.copy_(new_ht)
        fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b = self._ck_micro_tensors()
        self._ck_pass2_and_post(has_prev, ctrl, w_rms_all, inv_g_all, lr_2d, lr_1d,
                                fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b, inv_bc1_t, inv_bc2_t, inv_bcv_t, g_ptrs)

    def _ck_ctrl_block(self, g_feat, hg, ht):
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

    def _ck_pass2_and_post(self, has_prev, ctrl, w_rms_all, inv_g_all, lr_2d, lr_1d,
                           fc1_w, fc1_b, fc2_w, fc2_b, out_w, out_b, inv_bc1_t, inv_bc2_t, inv_bcv_t, g_ptrs):
        # Pass 2: 1 global launch (Micro-MLP + soft Cautious gate + W update + cosines!)
        self._p2_cos_stats.zero_()
        custom_flat_pass2(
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
        # Portable CPU / non-uniform dtype fallback matching custom kernel math exactly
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
                g_nes = _nesterov_grad(self.cfg, gd, st["m2"], m2_bc)
                g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
                u_n, n_rv = normuon_direction(g_2d, st["rv"], beta2=self.cfg.base_beta2, steps=self.ns_steps)
                st["rv"] = n_rv
                u_flat = u_n.reshape(-1).float()
                u_rms = torch.sqrt((u_flat * u_flat).mean() + 1e-16)
                u_feat = (u_flat / torch.clamp_min(u_rms, 1e-6)).clamp(-5.0, 5.0)
                base_dir = u_flat
                if self.cfg.use_spectral_cond:
                    # Exact step-0 Gram ratio matching custom kernel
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


class NWL(torch.optim.Optimizer):
    """Drop-in PyTorch `torch.optim.Optimizer` backed by NWL + custom Triton kernel."""
    def __init__(
        self,
        model_or_params: Union[nn.Module, Iterable[torch.Tensor]],
        editor: Optional[NWLEditor] = None,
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
                "NWL received a parameter iterable instead of an `nn.Module`. Parameter names are lost, "
                "so embeddings/lm_head/routers/norms cannot be excluded from Polar-Express NorMuon by name. "
                "Pass the `nn.Module` directly (e.g. `NWL(model, ...)`) to preserve layer classification.",
                UserWarning,
                stacklevel=2,
            )
            params = [p for p in model_or_params if p.requires_grad]
            model = _ParamContainer(params)
        if not params:
            raise ValueError("NWL received empty parameter list.")
        device = params[0].device
        super().__init__(params, dict(lr=lr_mult, total_steps=total_steps))
        if editor is None:
            if checkpoint_path is None:
                raise ValueError("Provide either `editor` or `checkpoint_path`.")
            editor = load_nwl_checkpoint(checkpoint_path, device)
        self._editor = editor
        self._last_loss = 1.0
        self._pending_loss: Optional[float] = None
        self._missing_loss_steps = 0
        self._warned_missing_loss = False
        self._engine = FastLiveNWLOptimizer(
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
                    "NWL.step() was called repeatedly without `loss`, `closure`, or `opt.set_loss(loss)`. "
                    "GlobalLossTracker will see a constant loss. When using `torch.amp.GradScaler`, call "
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
        base["nwl_engine"] = self._engine.state_dict()
        base["nwl_last_loss"] = self._last_loss
        return base

    def load_state_dict(self, state_dict: dict):
        sd = dict(state_dict)
        eng = sd.pop("nwl_engine", None)
        self._last_loss = float(sd.pop("nwl_last_loss", 1.0))
        super().load_state_dict(sd)
        if eng is not None:
            self._engine.load_state_dict(eng)
