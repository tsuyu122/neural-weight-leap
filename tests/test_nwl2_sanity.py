import copy
import unittest

import torch
import torch.nn.functional as F

from src.models_v2 import (
    IllConditionedQuad,
    build_llama_35m,
    build_llama_medium,
    build_llama_proxy,
    build_vit_cifar,
    build_vit_proxy,
)
from src.nwl2 import (
    NWL2,
    NWL2Config,
    NWL2Editor,
    load_nwl2_checkpoint,
    save_nwl2_checkpoint,
)
from src.triton_r6 import batched_polar_express_with_cond


class TestNWL2Sanity(unittest.TestCase):
    def test_models_v2_forward_and_param_counts(self):
        llama_p = build_llama_proxy(vocab_size=256)
        x_lm = torch.randint(0, 256, (2, 16))
        self.assertEqual(llama_p(x_lm).shape, (2, 16, 256))
        n_lp = sum(p.numel() for p in llama_p.parameters())
        self.assertGreater(n_lp, 400_000)

        vit_p = build_vit_proxy()
        x_im = torch.randn(2, 1, 28, 28)
        self.assertEqual(vit_p(x_im).shape, (2, 10))

        vit_c = build_vit_cifar()
        self.assertEqual(vit_c(torch.randn(2, 3, 32, 32)).shape, (2, 10))

        quad = IllConditionedQuad(rows=64, cols=64, log_kappa=3.5, seed=1)
        lq = quad()
        self.assertTrue(torch.isfinite(lq) and lq.item() > 0)

        # Ensure Llama-35M constructs cleanly on CPU meta/small check
        llama_35 = build_llama_35m(vocab_size=50257)
        n_35 = sum(p.numel() for p in llama_35.parameters())
        self.assertGreater(n_35, 25_000_000)
        self.assertLess(n_35, 60_000_000)
        print(f"Models v2 OK | llama_proxy={n_lp:,} | llama_35m(50k)={n_35:,}")

    def test_nwl2_editor_config_and_param_count(self):
        cfg = NWL2Config()
        ed = NWL2Editor(cfg)
        n_params = sum(p.numel() for p in ed.parameters())
        self.assertGreater(n_params, 400_000)
        self.assertLess(n_params, 1_500_000)
        print(f"NWL-2 default param count: {n_params:,}")

        # Toggle flags off
        cfg_small = NWL2Config(d_tensor=80, n_blocks=1, n_heads=4, use_cautious=False, use_spectral_cond=False)
        ed_s = NWL2Editor(cfg_small)
        self.assertLess(sum(p.numel() for p in ed_s.parameters()), 250_000)

    def test_batched_polar_express_with_cond(self):
        G = torch.randn(4, 32, 64)
        U, cond = batched_polar_express_with_cond(G, steps=5)
        self.assertEqual(U.shape, G.shape)
        self.assertEqual(cond.shape, (4,))
        self.assertTrue(torch.all((cond > 0.0) & (cond <= 1.0)))
        self.assertTrue(torch.isfinite(U).all())

    def test_nwl2_dropin_and_state_dict_resume(self):
        torch.manual_seed(0)
        m1 = build_vit_proxy()
        m2 = copy.deepcopy(m1)
        ed = NWL2Editor(NWL2Config(d_tensor=80, n_blocks=1, n_heads=4))
        opt1 = NWL2(m1, editor=ed, total_steps=50)
        x = torch.randn(4, 1, 28, 28)
        y = torch.randint(0, 10, (4,))

        for _ in range(3):
            opt1.zero_grad(set_to_none=True)
            l = F.cross_entropy(m1(x), y)
            l.backward()
            opt1.step(loss=l)

        m2.load_state_dict(copy.deepcopy(m1.state_dict()))
        opt2 = NWL2(m2, editor=ed, total_steps=50)
        opt2.load_state_dict(opt1.state_dict())

        opt1.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)
        l1 = F.cross_entropy(m1(x), y)
        l2 = F.cross_entropy(m2(x), y)
        l1.backward(); l2.backward()
        opt1.step(loss=l1); opt2.step(loss=l2)

        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.allclose(p1, p2, atol=1e-6), f"Resume diff: {(p1 - p2).abs().max().item()}")

    def test_nwl2_no_horizon_and_bf16_fallback(self):
        m = build_vit_proxy().to(torch.bfloat16)
        ed = NWL2Editor(NWL2Config(d_tensor=80, n_blocks=1, n_heads=4))
        opt = NWL2(m, editor=ed, total_steps=None)
        x = torch.randn(2, 1, 28, 28, dtype=torch.bfloat16)
        y = torch.randint(0, 10, (2,))
        w0 = next(m.parameters()).detach().clone()
        opt.zero_grad(set_to_none=True)
        l = F.cross_entropy(m(x), y)
        l.backward()
        opt.step(loss=l)
        self.assertFalse(torch.allclose(w0, next(m.parameters()).detach()))

    def test_checkpoint_roundtrip(self):
        import os, tempfile
        cfg = NWL2Config(d_tensor=96, n_blocks=1, n_heads=4, use_cautious=True, use_spectral_cond=False)
        ed = NWL2Editor(cfg)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "nwl2_test.safetensors")
            save_nwl2_checkpoint(ed, p, {"note": "unit_test"})
            ed2 = load_nwl2_checkpoint(p, torch.device("cpu"))
            self.assertEqual(ed2.cfg.d_tensor, 96)
            self.assertEqual(ed2.cfg.use_spectral_cond, False)
            for k in ed.state_dict():
                self.assertTrue(torch.equal(ed.state_dict()[k], ed2.state_dict()[k]))

    def test_zero_grad_fp16_safety(self):
        # Regression test for QLoRA step-1 freeze bug: lora_B == 0 -> grad(lora_A) == 0 -> FP16 +inf * 0 = NaN
        from src.triton_fused import batched_normuon_group_inplace
        from src.triton_r6 import batched_normuon_group_inplace_r6

        for fn_name, fn in [("r5", batched_normuon_group_inplace), ("r6", batched_normuon_group_inplace_r6)]:
            G = torch.zeros(2, 16, 64, dtype=torch.float16)
            G[1] = torch.randn(16, 64, dtype=torch.float16) * 0.05
            V = torch.zeros(2, 16, 1, dtype=torch.float32)
            U = torch.empty_like(G)
            res = fn(G, V, U, beta2=0.95, steps=5, has_row_v=False)
            inv_u = res[0] if isinstance(res, tuple) else res
            self.assertTrue(torch.isfinite(U).all(), f"{fn_name} U has NaN/Inf on zero-grad FP16 matrix")
            self.assertTrue(torch.isfinite(inv_u).all(), f"{fn_name} inv_u has NaN/Inf on zero-grad FP16 matrix")
            self.assertEqual(U[0].abs().max().item(), 0.0, f"{fn_name} zero-grad output must stay zero")
            if isinstance(res, tuple):
                self.assertTrue(torch.isfinite(res[1]).all(), f"{fn_name} spec_cond has NaN/Inf")

    def test_scale_invariant_meta_zeros_fan(self):
        cfg = NWL2Config(d_tensor=64, n_blocks=1, n_heads=4, scale_invariant_meta=True)
        ed = NWL2Editor(cfg)
        m = build_vit_proxy()
        opt = NWL2(m, editor=ed, total_steps=100, use_triton=False)
        # Slots 3 and 4 are log_fan_in and log_fan_out
        self.assertEqual(opt._engine.static_meta_t[:, 3:5].abs().max().item(), 0.0)

    def test_scale_corr_blocks_2d_dc_bias(self):
        cfg = NWL2Config(d_tensor=64, n_blocks=1, n_heads=4, scale_corr=True)
        ed = NWL2Editor(cfg)
        with torch.no_grad():
            ed.micro_out.weight.zero_()
            ed.micro_out.bias.fill_(10.0)  # huge DC poison bias!
        pf = torch.randn(1024, 8)
        g = torch.randn(1024)
        base_dir = torch.randn(1024) * 0.02
        w = torch.randn(1024)
        dw = ed.apply_micro_mlp(
            pf, g, torch.ones(12), torch.zeros(12),
            torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0),
            is_matrix_2d=True, base_dir=base_dir, w_flat=w, shape_scale=1.0,
        )
        expected = -torch.exp(ed.log_lr_2d) * base_dir
        self.assertTrue(torch.allclose(dw, expected, atol=1e-6), "2D DC bias leaked through scale_corr!")

    def test_load_official_nwl2_checkpoint(self):
        import os
        ckpt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "nwl2-1m.safetensors")
        self.assertTrue(os.path.exists(ckpt), f"Missing official checkpoint: {ckpt}")
        ed = load_nwl2_checkpoint(ckpt, torch.device("cpu"))
        self.assertEqual(sum(p.numel() for p in ed.parameters()), 1_004_656)
        self.assertTrue(ed.cfg.scale_corr)
        self.assertTrue(ed.cfg.scale_invariant_meta)

    def test_gradscaler_set_loss_and_warnings(self):
        import warnings
        from src.optim import NWL2 as NWL2ReExport
        self.assertIs(NWL2ReExport, NWL2)

        ed = NWL2Editor(NWL2Config(d_tensor=64, n_blocks=1, n_heads=4))
        m = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8))
        # Passing raw parameters emits warning
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _ = NWL2(m.parameters(), editor=ed, use_triton=False)
            self.assertTrue(any("parameter iterable" in str(w.message) for w in rec))

        # set_loss feeds GradScaler-style opt.step() without warning; missing loss warns on step 2
        opt = NWL2(m, editor=ed, use_triton=False)
        x = torch.randn(4, 16)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            for lv in (1.5, 1.2):
                opt.zero_grad()
                m(x).pow(2).mean().backward()
                opt.set_loss(lv)
                opt.step()
            self.assertFalse(any("without `loss`" in str(w.message) for w in rec))
            self.assertAlmostEqual(opt._last_loss, 1.2, places=6)

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            for _ in range(2):
                opt.zero_grad()
                m(x).pow(2).mean().backward()
                opt.step()
            self.assertTrue(any("without `loss`" in str(w.message) for w in rec))


if __name__ == "__main__":
    unittest.main()
