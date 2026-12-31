"""
CUDA + Triton custom-kernel Verification Suite (`tests/test_kernel_cuda.py`)
=============================================================
Skipped automatically on CPU-only runners; runs full GPU verification when CUDA + Triton
are available:
  1. The custom kernel Triton vs PyTorch reference parity (FP32 and BF16 master weights)
  2. CUDA Graph capture & replay vs eager custom kernel parity
  3. Intermittent `p.grad = None` safety (MoE / dynamic graphs)
  4. Portable `state_dict()` / `load_state_dict()` roundtrip GPU (Triton) <-> CPU (PyTorch)
  5. Multi-optimizer `_ck_wcache` isolation with distinct editors
"""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from nwl.core import NWL, NWLConfig, NWLEditor
from nwl.triton_fused import HAS_TRITON
import nwl.kernel as _kernel

HAS_CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON


def _make_tiny_lm():
    return nn.Sequential(
        nn.Linear(32, 64, bias=True),
        nn.GELU(),
        nn.Linear(64, 64, bias=False),
        nn.LayerNorm(64),
        nn.Linear(64, 32, bias=False),
    )


@unittest.skipUnless(HAS_CUDA_TRITON, "Requires CUDA GPU + Triton")
class TestKernelCuda(unittest.TestCase):
    def _make_editor(self, seed=0):
        torch.manual_seed(seed)
        cfg = NWLConfig(d_tensor=64, n_blocks=1, n_heads=4, scale_corr=True, scale_invariant_meta=True)
        return NWLEditor(cfg).cuda().eval()

    def test_ck_vs_pytorch_parity_fp32(self):
        ed = self._make_editor(0)
        torch.manual_seed(7)
        m_ref = _make_tiny_lm().cuda()
        m_custom = copy.deepcopy(m_ref)
        opt_ref = NWL(m_ref, editor=ed, use_triton=False, total_steps=10)
        opt_custom = NWL(m_custom, editor=ed, use_triton=True, quant_states=False, total_steps=10)
        self.assertTrue(opt_custom._engine.use_triton)

        for st in range(1, 7):
            torch.manual_seed(100 + st)
            x = torch.randn(8, 32, device="cuda")
            opt_ref.zero_grad(set_to_none=True)
            l_ref = m_ref(x).pow(2).mean()
            l_ref.backward()
            opt_ref.step(loss=l_ref)

            opt_custom.zero_grad(set_to_none=True)
            l_custom = m_custom(x).pow(2).mean()
            l_custom.backward()
            opt_custom.step(loss=l_custom)

        for p1, p2 in zip(m_ref.parameters(), m_custom.parameters()):
            self.assertTrue(torch.isfinite(p2).all())
            diff = (p1 - p2).abs().max().item()
            # custom kernel uses FP16 Tensor Cores for Polar Express on SM 7.5 vs FP32 in PyTorch ref
            self.assertLess(diff, 2e-2, f"custom kernel FP32 diverged from PyTorch ref: max_diff={diff}")

    def test_cuda_graph_capture_and_replay_vs_eager(self):
        ed = self._make_editor(1)
        torch.manual_seed(11)
        m_eager = _make_tiny_lm().cuda()
        m_graph = copy.deepcopy(m_eager)

        old_cg = _kernel.KERNEL_CUDA_GRAPH
        try:
            _kernel.KERNEL_CUDA_GRAPH = False
            opt_e = NWL(m_eager, editor=ed, use_triton=True, total_steps=20)
            for st in range(1, 9):
                torch.manual_seed(200 + st)
                x = torch.randn(8, 32, device="cuda")
                opt_e.zero_grad(set_to_none=True)
                loss = m_eager(x).pow(2).mean()
                loss.backward()
                opt_e.step(loss=loss)

            _kernel.KERNEL_CUDA_GRAPH = True
            opt_g = NWL(m_graph, editor=ed, use_triton=True, total_steps=20)
            for st in range(1, 9):
                torch.manual_seed(200 + st)
                x = torch.randn(8, 32, device="cuda")
                opt_g.zero_grad(set_to_none=True)
                loss = m_graph(x).pow(2).mean()
                loss.backward()
                opt_g.step(loss=loss)
            self.assertGreaterEqual(opt_g._engine._graph_captures, 1)
            self.assertFalse(opt_g._engine._graph_failed)
        finally:
            _kernel.KERNEL_CUDA_GRAPH = old_cg

        for p1, p2 in zip(m_eager.parameters(), m_graph.parameters()):
            diff = (p1 - p2).abs().max().item()
            # atomic_add FP32 reduction order can differ by ~1e-4 over 8 compounded steps
            self.assertLess(diff, 1e-3, f"CUDA Graph replay mismatch vs eager: {diff}")

    def test_intermittent_none_grad_safety(self):
        ed = self._make_editor(2)
        torch.manual_seed(19)
        m = _make_tiny_lm().cuda()
        opt = NWL(m, editor=ed, use_triton=True, total_steps=10)
        for st in range(1, 6):
            opt.zero_grad(set_to_none=True)
            loss = m(torch.randn(4, 32, device="cuda")).pow(2).mean()
            loss.backward()
            if st == 3:
                m[2].weight.grad = None  # drop a 2D matrix grad mid-run
            opt.step(loss=loss)
        for p in m.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_state_dict_gpu_cpu_portable_roundtrip(self):
        ed_gpu = self._make_editor(3)
        ed_cpu = copy.deepcopy(ed_gpu).cpu()
        torch.manual_seed(29)
        m_gpu = _make_tiny_lm().cuda()
        opt_gpu = NWL(m_gpu, editor=ed_gpu, use_triton=True, quant_states=False, total_steps=12)
        for st in range(1, 5):
            torch.manual_seed(300 + st)
            opt_gpu.zero_grad(set_to_none=True)
            loss = m_gpu(torch.randn(4, 32, device="cuda")).pow(2).mean()
            loss.backward()
            opt_gpu.step(loss=loss)

        sd_gpu = opt_gpu.state_dict()
        # GPU -> CPU resume
        m_cpu = copy.deepcopy(m_gpu).cpu()
        opt_cpu = NWL(m_cpu, editor=ed_cpu, use_triton=False, total_steps=12)
        opt_cpu.load_state_dict(sd_gpu)
        self.assertEqual(opt_cpu._engine.global_step, 4)
        self.assertTrue(any(st["m1"].abs().sum().item() > 0 for st in opt_cpu._engine._states))

        # CPU -> GPU resume
        sd_cpu = opt_cpu.state_dict()
        m_gpu2 = copy.deepcopy(m_cpu).cuda()
        opt_gpu2 = NWL(m_gpu2, editor=ed_gpu, use_triton=True, quant_states=False, total_steps=12)
        opt_gpu2.load_state_dict(sd_cpu)
        self.assertIsNone(opt_gpu2._engine._graph)
        self.assertGreater(opt_gpu2._engine._flat_m1.abs().sum().item(), 0.0)
        # Step cleanly after resume
        opt_gpu2.zero_grad(set_to_none=True)
        loss = m_gpu2(torch.randn(4, 32, device="cuda")).pow(2).mean()
        loss.backward()
        opt_gpu2.step(loss=loss)
        for p in m_gpu2.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_multi_optimizer_wcache_isolation(self):
        ed1 = self._make_editor(10)
        ed2 = self._make_editor(20)
        m1 = _make_tiny_lm().cuda()
        m2 = _make_tiny_lm().cuda()
        opt1 = NWL(m1, editor=ed1, use_triton=True, total_steps=10)
        opt2 = NWL(m2, editor=ed2, use_triton=True, total_steps=10)
        for st in range(1, 6):
            for m, opt in ((m1, opt1), (m2, opt2)):
                opt.zero_grad(set_to_none=True)
                loss = m(torch.randn(4, 32, device="cuda")).pow(2).mean()
                loss.backward()
                opt.step(loss=loss)
        self.assertGreaterEqual(opt1._engine._graph_captures, 1)
        self.assertGreaterEqual(opt2._engine._graph_captures, 1)
        self.assertLessEqual(opt1._engine._graph_captures, 1)
        self.assertLessEqual(opt2._engine._graph_captures, 1)


if __name__ == "__main__":
    unittest.main()
