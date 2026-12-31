"""
CPU Unit Sanity Tests for NWL-1-110K, Spectral Primitives, and v4 Proxy Architectures.
"""

import unittest
import torch
import torch.nn.functional as F

from nwl.models_v4 import (
    DenseGQATransformer,
    HybridO1MoDTransformer,
    LoRAAdaptedLM,
    SparseMoETransformer,
)
from legacy.first_prototype.model import FastLiveNWL1Optimizer, NWL1Editor, extract_tensor_meta_v4
from nwl.spectral import build_normuon_optimizer, polar_express_orthogonalize, safe_aspect_scale


class TestNWL1Sanity(unittest.TestCase):
    def test_param_count_near_110k(self):
        ed = NWL1Editor()
        n = sum(p.numel() for p in ed.parameters())
        print(f"NWL-1 parameter count: {n:,}")
        self.assertGreater(n, 85_000)
        self.assertLess(n, 140_000)

    def test_safe_aspect_scale_lora_fix(self):
        # Thin LoRA 3072x16 must return 1.0 (not 13.85!)
        self.assertEqual(safe_aspect_scale(3072, 16), 1.0)
        self.assertEqual(safe_aspect_scale(16, 3072), 1.0)
        # Tall MLP 4096x1024 clamped to 2.0
        self.assertEqual(safe_aspect_scale(4096, 1024), 2.0)
        # Square matrix -> 1.0
        self.assertEqual(safe_aspect_scale(512, 512), 1.0)

    def test_polar_express_and_normuon_step(self):
        torch.manual_seed(0)
        g = torch.randn(32, 64)
        u = polar_express_orthogonalize(g, steps=5)
        self.assertTrue(torch.isfinite(u).all())

        mdl = DenseGQATransformer(vocab_size=32, d=64, n_layers=2, n_heads=4, n_kv_heads=2)
        opt = build_normuon_optimizer(mdl, muon_lr=0.01, adam_lr=0.002)
        x = torch.randint(0, 32, (2, 16))
        loss = F.cross_entropy(mdl(x).view(-1, 32), x.view(-1))
        loss.backward()
        opt.step()
        for p in mdl.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_all_v4_proxy_models_forward(self):
        x = torch.randint(0, 32, (2, 16))
        for cls, kw in [
            (DenseGQATransformer, dict(vocab_size=32, d=64, n_layers=2)),
            (HybridO1MoDTransformer, dict(vocab_size=32, d=64, n_layers=2)),
            (SparseMoETransformer, dict(vocab_size=32, d=64, n_layers=2, n_experts=4, expert_hidden=32)),
            (LoRAAdaptedLM, dict(vocab_size=32, d=64, n_layers=2, r=8)),
        ]:
            m = cls(**kw)
            y = m(x)
            self.assertEqual(y.shape, (2, 16, 32))
            self.assertTrue(torch.isfinite(y).all())

    def test_fast_live_nwl1_and_binary_search_leap(self):
        torch.manual_seed(7)
        device = torch.device("cpu")
        ed = NWL1Editor().to(device)
        mdl = SparseMoETransformer(vocab_size=32, d=64, n_layers=2, n_experts=4, expert_hidden=32).to(device)
        opt = FastLiveNWL1Optimizer(mdl, ed, device)
        x = torch.randint(0, 32, (4, 16), device=device)

        def probe(m):
            with torch.no_grad():
                return float(F.cross_entropy(m(x).view(-1, 32), x.view(-1)).item())

        for _ in range(3):
            mdl.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(x).view(-1, 32), x.view(-1))
            loss.backward()
            info = opt.step(float(loss.item()), use_amp=False)
            self.assertTrue(0.0 <= info["mean_conf"] < 1.0)
            self.assertTrue(1.0 < info["mean_scale"] < 10.0)

        w_before = [p.detach().clone() for p in mdl.parameters() if p.requires_grad]
        res = opt.leap_of_faith_binary_search(probe, alphas=(1.0, 0.5, 0.25), min_conf=0.0)
        self.assertIn("accepted", res)
        if not res["accepted"]:
            # Verify EXACT rollback!
            for wb, p in zip(w_before, [p for p in mdl.parameters() if p.requires_grad]):
                self.assertLess((wb - p.detach()).abs().max().item(), 1e-6)

    def test_sparse_moe_large_meta_and_lora_flag(self):
        m = LoRAAdaptedLM(vocab_size=32, d=256, n_layers=2, r=16)
        meta = extract_tensor_meta_v4(m)
        self.assertTrue(all(x["is_low_rank"] == 1.0 for x in meta))
        self.assertTrue(all(x["aspect_scale"] == 1.0 for x in meta))

    def test_load_official_safetensors_checkpoint(self):
        import os
        from safetensors.torch import load_file
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "nwl1-110k.safetensors")
        if not os.path.exists(path):
            self.skipTest("Official safetensors checkpoint not present")
        ed = NWL1Editor()
        sd = load_file(path, device="cpu")
        ed.load_state_dict(sd, strict=False)
        for p in ed.parameters():
            self.assertTrue(torch.isfinite(p).all())


if __name__ == "__main__":
    unittest.main()
