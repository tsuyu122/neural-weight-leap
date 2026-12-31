"""The weight-decay variant release criterion and the NorMuon-EMA control (scripts/variant_common.py)."""
import unittest

import torch

from scripts.variant_common import build_normuon_ema, verdict


def inputs(new_fineweb=(4.50, 4.51, 4.49), task_new=1.00, ms_new=12.5):
    seeds = ("101", "202", "303")
    return (
        {"variant": dict(zip(seeds, new_fineweb)), "control": dict.fromkeys(seeds, 4.56)},
        {"nwl": {"task": 1.0}, "variant": {"task": task_new}},
        {"nwl": {"raw": 2.2}, "variant": {"raw": 2.2}},
        {"nwl": {"m": 12.0}, "variant": {"m": ms_new}},
    )


class TestCriterion(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(verdict(*inputs())["status"], "pass")

    def test_fails_when_gain_is_within_noise(self):
        self.assertEqual(verdict(*inputs(new_fineweb=(4.50, 4.58, 4.55)))["status"], "fail")

    def test_fails_on_regression_or_overhead(self):
        self.assertEqual(verdict(*inputs(task_new=1.02))["status"], "fail")
        self.assertEqual(verdict(*inputs(ms_new=13.5))["status"], "fail")

    def test_missing_data_never_passes(self):
        fineweb, multi, qlora, overhead = inputs()
        self.assertEqual(verdict(fineweb, multi, {}, overhead)["status"], "incomplete")
        two = {arm: {k: v[k] for k in ("101", "202")} for arm, v in fineweb.items()}
        self.assertEqual(verdict(two, multi, qlora, overhead)["status"], "incomplete")


class TestControlOptimizer(unittest.TestCase):
    def test_first_step_and_adam_groups(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.LayerNorm(16))
        opt = build_normuon_ema(model)
        n_groups = len(opt.param_groups)
        before = [p.detach().clone() for p in model.parameters()]
        model(torch.randn(8, 16)).pow(2).mean().backward()
        opt.step()
        self.assertEqual(len(opt.param_groups), n_groups)
        for old, p in zip(before, model.parameters()):
            self.assertTrue(torch.isfinite(p).all())
            self.assertFalse(torch.equal(old, p))


if __name__ == "__main__":
    unittest.main()
