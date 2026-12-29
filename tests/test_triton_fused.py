"""Unit tests for batched Polar-Express NorMuon (`nwl/triton_fused.py`)."""
import unittest
import torch

from nwl.spectral import normuon_direction
from nwl.triton_fused import batched_normuon_directions


class TestTritonFused(unittest.TestCase):
    def test_batched_normuon_matches_serial(self):
        torch.manual_seed(0)
        gs = [torch.randn(32, 64), torch.randn(32, 64), torch.randn(48, 16), None, torch.randn(48, 16)]
        rvs = [None] * len(gs)

        u_batched, rv_batched = batched_normuon_directions(gs, rvs, beta2=0.95, steps=5)
        for i, g in enumerate(gs):
            if g is None:
                self.assertIsNone(u_batched[i])
                continue
            u_ref, rv_ref = normuon_direction(g, None, beta2=0.95, steps=5)
            diff_u = (u_batched[i] - u_ref).abs().max().item()
            diff_rv = (rv_batched[i] - rv_ref).abs().max().item()
            self.assertLess(diff_u, 1e-4)
            self.assertLess(diff_rv, 1e-4)


if __name__ == "__main__":
    unittest.main()
