import copy
import unittest

import torch
import torch.nn as nn

from nwl.models import CompactCNN
from legacy.first_prototype.model import NWL1Editor
from legacy.first_prototype.optim import NWL1


class TestNWL15API(unittest.TestCase):
    def test_dropin_optimizer_autoload_and_steps(self):
        torch.manual_seed(0)
        model = CompactCNN(num_classes=10)
        opt = NWL1(model, total_steps=20, enable_leap=False)
        self.assertIsInstance(opt, torch.optim.Optimizer)
        self.assertFalse(opt._engine.enable_leap)

        x = torch.randn(4, 1, 28, 28)
        y = torch.randint(0, 10, (4,))
        w_before = next(model.parameters()).detach().clone()

        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step(loss=loss)
        w_after1 = next(model.parameters()).detach().clone()
        self.assertFalse(torch.allclose(w_before, w_after1))

        # Plain opt.step() without explicit loss should also work cleanly
        opt.zero_grad(set_to_none=True)
        loss2 = nn.functional.cross_entropy(model(x), y)
        loss2.backward()
        opt.step()
        w_after2 = next(model.parameters()).detach().clone()
        self.assertFalse(torch.allclose(w_after1, w_after2))

    def test_state_dict_exact_resume_parity(self):
        torch.manual_seed(7)
        m1 = CompactCNN(num_classes=10)
        m2 = copy.deepcopy(m1)
        opt1 = NWL1(m1, total_steps=50, enable_leap=False)
        x = torch.randn(4, 1, 28, 28)
        y = torch.randint(0, 10, (4,))

        for _ in range(3):
            opt1.zero_grad(set_to_none=True)
            l = nn.functional.cross_entropy(m1(x), y)
            l.backward()
            opt1.step(loss=l)

        # Save model + optimizer state and resume into m2/opt2
        m2.load_state_dict(copy.deepcopy(m1.state_dict()))
        opt2 = NWL1(m2, total_steps=50, enable_leap=False)
        opt2.load_state_dict(opt1.state_dict())

        # Next step must produce identical weights on both!
        opt1.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)
        l1 = nn.functional.cross_entropy(m1(x), y)
        l2 = nn.functional.cross_entropy(m2(x), y)
        l1.backward(); l2.backward()
        opt1.step(loss=l1); opt2.step(loss=l2)

        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.allclose(p1, p2, atol=1e-6), f"Resume mismatch: {(p1 - p2).abs().max().item()}")

    def test_enable_leap_guard_and_bf16_fallback(self):
        model = CompactCNN(num_classes=10)
        opt = NWL1(model, enable_leap=False)
        with self.assertRaises(RuntimeError):
            opt.leap(lambda m: 1.0)

        # Native BF16 model must update weights cleanly (no silent no-op!)
        m_bf16 = CompactCNN(num_classes=10).to(torch.bfloat16)
        opt_bf16 = NWL1(m_bf16, enable_leap=False)
        x = torch.randn(2, 1, 28, 28, dtype=torch.bfloat16)
        y = torch.randint(0, 10, (2,))
        w0 = next(m_bf16.parameters()).detach().clone()
        opt_bf16.zero_grad(set_to_none=True)
        l = nn.functional.cross_entropy(m_bf16(x), y)
        l.backward()
        opt_bf16.step(loss=l)
        self.assertFalse(torch.allclose(w0, next(m_bf16.parameters()).detach()))

    def test_editor_has_log_lr_low_rank_param(self):
        ed = NWL1Editor()
        self.assertTrue(hasattr(ed, "log_lr_low_rank"))
        self.assertAlmostEqual(float(torch.exp(ed.log_lr_low_rank).item()), 0.0035, places=4)


if __name__ == "__main__":
    unittest.main()
