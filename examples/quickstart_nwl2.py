"""
Quickstart: Zero-Shot Training with Frozen NWL-2 (1.0M params) + R6
===================================================================
Demonstrates the drop-in `NWL2(torch.optim.Optimizer)` API using the bundled
`checkpoints/nwl2-1m.safetensors` checkpoint.

Run from repo root:
    python examples/quickstart_nwl2.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from src.models_v4 import SparseMoETransformer
from src.nwl2 import NWL2


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = SparseMoETransformer(vocab_size=32, d=64, n_layers=2, n_experts=4, expert_hidden=32).to(device)
    opt = NWL2(model, checkpoint_path="checkpoints/nwl2-1m.safetensors", lr_mult=1.0, total_steps=30)

    x = torch.randint(0, 32, (16, 24), device=device)
    print(f"NWL-2 + R6 | Device: {device} | Target: SparseMoETransformer ({sum(p.numel() for p in model.parameters()):,} params)")
    for step in range(1, 31):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, 32), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(loss=loss)
        if step == 1 or step % 5 == 0:
            print(f"  step {step:2d}/30 | loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
