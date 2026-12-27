"""
Quickstart: Zero-Shot Training with Frozen NWL-1 (102K params)
==============================================================
Demonstrates drop-in optimization of any PyTorch model using the frozen
`checkpoints/nwl1.pt` learned optimizer modulator (FiLM + residual Micro-MLP
on top of Polar-Express NorMuon / Adam directions) with reversible in-place
Binary-Search Leap-of-Faith.

Run from repo root:
    python examples/quickstart_nwl1.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from src.models_v4 import SparseMoETransformer
from src.nwl1 import FastLiveNWL1Optimizer, NWL1Editor


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("checkpoints/nwl1.pt", map_location=device, weights_only=False)
    editor = NWL1Editor(**ckpt["config"]).to(device)
    editor.load_state_dict(ckpt["state_dict"], strict=False)
    editor.eval()

    # Tiny synthetic Sparse MoE sequence task
    torch.manual_seed(0)
    model = SparseMoETransformer(vocab_size=32, d=64, n_layers=2, n_experts=4, expert_hidden=32).to(device)
    opt = FastLiveNWL1Optimizer(model, editor, device)

    x = torch.randint(0, 32, (16, 24), device=device)

    @torch.no_grad()
    def probe_fn(m):
        return float(F.cross_entropy(m(x[:, :-1]).reshape(-1, 32), x[:, 1:].reshape(-1)).item())

    print(f"NWL-1 params: {ckpt['n_params']:,} | Target: SparseMoETransformer ({sum(p.numel() for p in model.parameters()):,} params)")
    for step in range(1, 31):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, 32), x[:, 1:].reshape(-1))
        loss.backward()
        info = opt.step(float(loss.item()), use_amp=False)
        leap_msg = ""
        if step >= 8 and step % 8 == 0:
            res = opt.leap_of_faith_binary_search(probe_fn, alphas=(1.0, 0.5, 0.25))
            leap_msg = f" | leap accepted={res['accepted']} alpha={res['alpha']}"
        if step == 1 or step % 5 == 0:
            print(f"  step {step:2d} | loss={loss.item():.4f} | conf={info['mean_conf']:.2f}{leap_msg}")


if __name__ == "__main__":
    main()
