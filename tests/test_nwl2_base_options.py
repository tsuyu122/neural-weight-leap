"""Base-direction options of NWL2Config (groundwork for the NWL-2.5 experiment)."""
import copy
import unittest

import torch
import torch.nn.functional as F

from nwl.nwl2 import NWL2, NWL2Config, NWL2Editor, load_nwl2_checkpoint
from nwl.nwl2.editor import _nesterov_grad


def _train(cfg_kwargs, steps=4):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16))
    torch.manual_seed(1)
    editor = NWL2Editor(NWL2Config(d_tensor=48, n_blocks=1, n_heads=4, **cfg_kwargs))
    x, y = torch.randn(32, 16), torch.randint(0, 16, (32,))
    opt = NWL2(model, editor=editor, total_steps=steps)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step(loss=loss)
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


class TestBaseDirectionOptions(unittest.TestCase):
    def test_defaults_are_nwl2(self):
        cfg = NWL2Config()
        self.assertEqual((cfg.base_momentum, cfg.base_beta2, cfg.max_wd), ("ema", 0.95, 0.004))
        official = load_nwl2_checkpoint("checkpoints/nwl2-1m.safetensors", torch.device("cpu")).cfg
        self.assertEqual((official.base_momentum, official.base_beta2, official.max_wd), ("ema", 0.95, 0.004))

    def test_options_change_the_update(self):
        base = _train({})
        self.assertTrue(torch.equal(base, _train({"base_momentum": "ema", "base_beta2": 0.95})))
        self.assertFalse(torch.equal(base, _train({"base_beta2": 0.99})))
        self.assertFalse(torch.equal(base, _train({"base_momentum": "sum"})))

    def test_sum_momentum_matches_a_sum_buffer(self):
        torch.manual_seed(0)
        m2 = torch.zeros(8, 8)
        buf = torch.zeros(8, 8)
        for t in range(1, 6):
            g = torch.randn(8, 8)
            m2 = m2 * 0.95 + g * 0.05
            buf = buf * 0.95 + g
            got = _nesterov_grad(NWL2Config(base_momentum="sum"), g, m2, m2 / (1.0 - 0.95 ** t))
            torch.testing.assert_close(got, g + 0.95 * buf)

    def test_config_roundtrip_and_validation(self):
        cfg = NWL2Config(base_beta2=0.99, max_wd=0.08)
        self.assertEqual(NWL2Config.from_dict(copy.deepcopy(cfg.to_dict())), cfg)
        with self.assertRaises(ValueError):
            NWL2Config(base_momentum="nesterov")
        with self.assertRaises(ValueError):
            NWL2Config(base_beta2=1.0)


if __name__ == "__main__":
    unittest.main()
