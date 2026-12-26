"""
Minimal example: load the frozen ~25K-param NeuralOpt checkpoint and use it
zero-shot to train an arbitrary PyTorch model from scratch (no AdamW/SGD!).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.neural_opt import HierarchicalNeuralOptimizer, LiveNeuralOptimizer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Load frozen pretrained NeuralOpt-Pure (~25,158 params)
    editor = HierarchicalNeuralOptimizer(use_muon_feature=False).to(device)
    editor.load_state_dict(torch.load("checkpoints/neural_opt_pure.pt", map_location=device, weights_only=True))
    editor.eval()

    # 2. Define any arbitrary PyTorch model (never seen during editor training)
    model = nn.Sequential(
        nn.Linear(32, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Linear(64, 4),
    ).to(device)

    # 3. Wrap model with LiveNeuralOptimizer — no AdamW/SGD underneath!
    opt = LiveNeuralOptimizer(model, editor, device)

    # Synthetic classification problem
    X = torch.randn(256, 32, device=device)
    W_true = torch.randn(32, 4, device=device)
    y = (X @ W_true).argmax(dim=1)

    for step in range(40):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step(float(loss.item()), use_amp=(device.type == "cuda"))
        if step in (0, 9, 19, 39):
            acc = (model(X).argmax(dim=1) == y).float().mean().item() * 100
            print(f"step {step+1:2d}/40 | loss={loss.item():.4f} | acc={acc:.1f}%")


if __name__ == "__main__":
    main()
