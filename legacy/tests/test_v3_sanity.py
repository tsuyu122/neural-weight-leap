"""Automated sanity tests for Neural Weight Leap v3."""
import math
import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

from legacy.editor import GlobalLossTracker, HierarchicalLeapEditor, OnlineTrajectoryState
from nwl.models import (
    CompactCNN,
    ConvAutoencoder,
    ResNetTiny,
    WideCNN,
    WideConvAutoencoder,
    YOCOLanguageModel,
    count_params,
)
from legacy.muon import build_muon_optimizer
from legacy.neural_opt import HierarchicalNeuralOptimizer, LiveNeuralOptimizer


class TestNeuralWeightLeapV3(unittest.TestCase):
    def test_global_loss_tracker_scale_invariance(self):
        t1 = GlobalLossTracker(leap_k=8)
        t2 = GlobalLossTracker(leap_k=8)
        losses = [2.3, 1.9, 1.6, 1.4, 1.25]
        for lv in losses:
            f1 = t1.update_and_get_features(lv, 0.1, 10.0, torch.device("cpu"))
            f2 = t2.update_and_get_features(lv * 1000.0, 0.1, 10.0, torch.device("cpu"))
        # Scale-invariant relative velocity, ratio, accel, SNR, gap must match!
        for idx in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
            self.assertAlmostEqual(float(f1[idx]), float(f2[idx]), places=4, msg=f"Feature {idx} not scale-invariant")

    def test_arbitrary_tensor_dimensions_zero_nan(self):
        class MixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.c1 = nn.Conv1d(3, 8, 3, padding=1)
                self.c2 = nn.Conv2d(4, 12, 3, padding=1)
                self.gn = nn.GroupNorm(4, 12)
                self.fc = nn.Linear(12, 10)
                self.bias_vec = nn.Parameter(torch.zeros(10))

        for use_muon in (False, True):
            ed = HierarchicalNeuralOptimizer(use_muon_feature=use_muon)
            m = MixedModel()
            opt = LiveNeuralOptimizer(m, ed, torch.device("cpu"))
            for _ in range(3):
                for p in m.parameters():
                    p.grad = torch.randn_like(p) * 0.1
                dw_n, cos_l = opt.step(1.5, use_amp=False)
                self.assertTrue(math.isfinite(dw_n))
                for p in m.parameters():
                    self.assertTrue(torch.isfinite(p).all())
                self.assertEqual(len(cos_l), len(list(m.parameters())))

    def test_wide_conv_ae_forward(self):
        m = WideConvAutoencoder()
        x = torch.randn(2, 3, 32, 32)
        y = m(x)
        self.assertEqual(y.shape, x.shape)
        self.assertGreater(count_params(m), 900_000)

    def test_leap_editor_shape_and_finiteness(self):
        ed = HierarchicalLeapEditor(hidden_ctrl=64, hidden_micro=16)
        m = CompactCNN()
        ts = OnlineTrajectoryState(m, torch.device("cpu"))
        lt = GlobalLossTracker(leap_k=8)
        params = [p for p in m.parameters() if p.requires_grad]
        prev = [p.detach().reshape(-1).clone() for p in params]
        with torch.no_grad():
            for p in params:
                p.add_(torch.randn_like(p) * 1e-3)
        gd, gw = ts.update(params, prev)
        gf = lt.update_and_get_features(2.2, gd, gw, torch.device("cpu"))
        leaps = ts.predict_leap(ed, m, gf, use_amp=False)
        for p, lp in zip(params, leaps):
            self.assertEqual(p.shape, lp.shape)
            self.assertTrue(torch.isfinite(lp).all())

    def test_muon_determinism(self):
        def run_once():
            torch.manual_seed(7)
            m = CompactCNN()
            opt = build_muon_optimizer(m, muon_lr=0.02, adam_lr=3e-3)
            x = torch.randn(4, 1, 28, 28)
            y = torch.tensor([0, 1, 2, 3])
            opt.zero_grad()
            loss = F.cross_entropy(m(x), y)
            loss.backward()
            opt.step()
            return float(loss.item()), float(m.conv1.weight.sum().item())

        self.assertEqual(run_once(), run_once())

    def test_yoco_forward(self):
        m = YOCOLanguageModel(vocab_size=256, dim=64, n_self=1, n_cross=1, n_heads=4, max_seq_len=32, window_size=16)
        idx = torch.randint(0, 256, (2, 16))
        out = m(idx)
        self.assertEqual(out.shape, (2, 16, 256))


if __name__ == "__main__":
    unittest.main()
