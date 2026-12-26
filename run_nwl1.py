"""
NWL-1 End-to-End Training & Zero-Shot Multi-Architecture Benchmark Suite
========================================================================
Trains NWL-1 (102,276 params) on a 6-task proxy soup (DenseGQA, HybridO1MoD,
SparseMoE, LoRA-LM, CompactCNN, ConvAutoencoder-MSE) using 3 stages:
  Stage A: Polar-Express NorMuon + AdamW spectral imitation
  Stage B: Differentiable 4-step unrolled meta-loss via torch.func.functional_call
  Stage C: Direct post-leap val_loss meta-training for per-layer confidence c[l] & scale s[l]

Then benchmarks ZERO-SHOT (2 seeds each, strict CUDA-synced wall-clock time!) on:
  1. YOCO-Medium (~13.5M, unseen Dense LM, TinyShakespeare)
  2. SparseMoE-Large (~14.4M, 8 experts Top-2, unseen Sparse MoE LM, TinyShakespeare)
  3. ResNetTiny (~4.0M, unseen CIFAR-10 Vision CE)
  4. WideConvAutoencoder (~1.0M, unseen CIFAR-10 RGB MSE)
"""

import json
import math
import os
import random
import sys
import time
from typing import Callable, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from src.datasets import (
    load_cifar10,
    load_fashion_mnist,
    load_tiny_shakespeare,
    make_ae_fns,
    make_cls_fns,
    make_lm_fns,
)
from src.models import (
    CompactCNN,
    ConvAutoencoder,
    ResNetTiny,
    WideConvAutoencoder,
    YOCOLanguageModel,
    count_params,
)
from src.models_v4 import (
    DenseGQATransformer,
    HybridO1MoDTransformer,
    LoRAAdaptedLM,
    SparseMoETransformer,
    build_sparse_moe_large,
)
from src.nwl1 import FastLiveNWL1Optimizer, NWL1Editor, train_nwl1_3stage
from src.spectral import build_normuon_optimizer


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_ae_3tuple(ds, batch_size, device, seed):
    sfn, pfn = make_ae_fns(ds, batch_size, device, seed)
    return sfn, pfn, lambda m: {"loss": pfn(m)}


def build_proxy_soup(fmnist, shkspr, device: torch.device) -> List[dict]:
    """Build 6-task multi-architecture proxy soup (all 171K–1.3M trainable params!)."""
    vs = shkspr["vocab_size"]
    tr_lm = shkspr["train"]
    n_lm = tr_lm.size(0)
    seq_len = 64

    def make_lm_func_loss(seed_off: int, bs: int = 16, split: str = "train"):
        tok_src = shkspr[split]
        n_src = tok_src.size(0)
        rng = torch.Generator(device=device).manual_seed(seed_off)
        def fl(model, pdict, step_idx):
            starts = torch.randint(0, n_src - seq_len - 1, (bs,), generator=rng, device=device)
            idx = starts.unsqueeze(1) + torch.arange(seq_len + 1, device=device).unsqueeze(0)
            toks = tok_src[idx]
            logits = functional_call(model, pdict, (toks[:, :-1],))
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), toks[:, 1:].reshape(-1))
        return fl

    def make_cls_func_loss(ds, seed_off: int, bs: int = 64, split: str = "train"):
        X_src = ds["train_X"] if split == "train" else ds["probe_X"]
        y_src = ds["train_y"] if split == "train" else ds["probe_y"]
        rng = torch.Generator(device=device).manual_seed(seed_off)
        n_src = X_src.size(0)
        def fl(model, pdict, step_idx):
            idx = torch.randint(0, n_src, (bs,), generator=rng, device=device)
            xb, yb = X_src[idx], y_src[idx]
            logits = functional_call(model, pdict, (xb,))
            return F.cross_entropy(logits, yb)
        return fl

    def make_ae_func_loss(ds, seed_off: int, bs: int = 64, split: str = "train"):
        X_src = ds["train_X"] if split == "train" else ds["probe_X"]
        rng = torch.Generator(device=device).manual_seed(seed_off)
        n_src = X_src.size(0)
        def fl(model, pdict, step_idx):
            idx = torch.randint(0, n_src, (bs,), generator=rng, device=device)
            clean = X_src[idx]
            noisy = clean + 0.25 * torch.randn_like(clean)
            recon = functional_call(model, pdict, (noisy,))
            return F.mse_loss(recon, clean)
        return fl

    return [
        {
            "name": "DenseGQA",
            "factory": lambda: DenseGQATransformer(vocab_size=vs, d=128, n_layers=3, n_heads=4, n_kv_heads=2, max_seq=128),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(11, split="train"),
            "val_func_loss": make_lm_func_loss(111, split="probe"),
        },
        {
            "name": "HybridO1MoD",
            "factory": lambda: HybridO1MoDTransformer(vocab_size=vs, d=128, n_layers=3, n_heads=4, max_seq=128),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(22, split="train"),
            "val_func_loss": make_lm_func_loss(122, split="probe"),
        },
        {
            "name": "SparseMoE",
            "factory": lambda: SparseMoETransformer(vocab_size=vs, d=96, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=6, expert_hidden=64, max_seq=128),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(33, split="train"),
            "val_func_loss": make_lm_func_loss(133, split="probe"),
        },
        {
            "name": "LoRA-LM",
            "factory": lambda: LoRAAdaptedLM(vocab_size=vs, d=128, n_layers=3, r=16),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(44, split="train"),
            "val_func_loss": make_lm_func_loss(144, split="probe"),
        },
        {
            "name": "CompactCNN",
            "factory": lambda: CompactCNN(num_classes=10),
            "make_fns": lambda s: make_cls_fns(fmnist, 64, device, s),
            "func_loss": make_cls_func_loss(fmnist, 55, split="train"),
            "val_func_loss": make_cls_func_loss(fmnist, 155, split="probe"),
        },
        {
            "name": "ConvAE-MSE",
            "factory": lambda: ConvAutoencoder(),
            "make_fns": lambda s: make_ae_3tuple(fmnist, 64, device, s),
            "func_loss": make_ae_func_loss(fmnist, 66, split="train"),
            "val_func_loss": make_ae_func_loss(fmnist, 166, split="probe"),
        },
    ]


def run_single_eval(
    task_name: str,
    model_fn: Callable[[], nn.Module],
    make_fns_fn: Callable[[int], tuple],
    method: str,
    editor: NWL1Editor,
    device: torch.device,
    num_steps: int,
    seed: int,
    eval_every: int = 25,
    leap_every: int = 8,
    adam_lr: float = 1e-3,
    normuon_lr: float = 0.015,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_fn().to(device)
    sfn, pfn, vfn = make_fns_fn(seed)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    opt = None
    live = None
    if method == "adamw":
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=adam_lr, weight_decay=1e-4)
    elif method == "normuon":
        opt = build_normuon_optimizer(model, muon_lr=normuon_lr, adam_lr=adam_lr * 2.0, wd=1e-4)
    elif method in ("nwl1", "nwl1_leap"):
        live = FastLiveNWL1Optimizer(model, editor, device)
    else:
        raise ValueError(method)

    init_v = vfn(model)
    curve = [{"step": 0, "wall_sec": 0.0, **init_v}]
    wall = 0.0
    leap_stats = {"attempts": 0, "accepted": 0, "alpha_sum": 0.0, "probes": 0, "alpha_hist": {"1.0": 0, "0.5": 0, "0.25": 0, "0.125": 0, "0.0": 0}}
    conf_samples = []

    for step in range(1, num_steps + 1):
        sync()
        t0 = time.perf_counter()
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = sfn(model, step)
        loss.backward()
        loss_val = float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)

        if opt is not None:
            opt.step()
        else:
            info = live.step(loss_val, use_amp=True)
            conf_samples.append(info["mean_conf"])
            if method == "nwl1_leap" and step >= 10 and (step % leap_every == 0):
                leap_stats["attempts"] += 1
                res = live.leap_of_faith_binary_search(pfn, alphas=(1.0, 0.5, 0.25, 0.125), min_conf=0.10)
                leap_stats["probes"] += res["probes"]
                a_key = str(res["alpha"]) if str(res["alpha"]) in leap_stats["alpha_hist"] else "0.0"
                leap_stats["alpha_hist"][a_key] += 1
                if res["accepted"]:
                    leap_stats["accepted"] += 1
                    leap_stats["alpha_sum"] += res["alpha"]
        sync()
        wall += time.perf_counter() - t0

        if step % eval_every == 0 or step == num_steps:
            v = vfn(model)
            curve.append({"step": step, "wall_sec": wall, **v})

    acc_rate = (leap_stats["accepted"] / leap_stats["attempts"]) if leap_stats["attempts"] > 0 else 0.0
    mean_alpha = (leap_stats["alpha_sum"] / leap_stats["accepted"]) if leap_stats["accepted"] > 0 else 0.0
    return {
        "task": task_name,
        "method": method,
        "seed": seed,
        "final": curve[-1],
        "wall_sec": wall,
        "ms_per_step": 1000.0 * wall / num_steps,
        "curve": curve,
        "leap_attempts": leap_stats["attempts"],
        "leap_accepted": leap_stats["accepted"],
        "leap_accept_rate": acc_rate,
        "leap_mean_alpha": mean_alpha,
        "leap_alpha_hist": leap_stats["alpha_hist"],
        "mean_conf": float(np.mean(conf_samples)) if conf_samples else 0.0,
    }


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results/v4_nwl1", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NWL-1 Research Suite | device={device} ===", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    data_dir = os.environ.get("NWL_DATA_DIR", "/content/data")
    fmnist = load_fashion_mnist(data_dir, device)
    cifar = load_cifar10(data_dir, device)
    shkspr = load_tiny_shakespeare(data_dir, device)

    soup = build_proxy_soup(fmnist, shkspr, device)
    print("\nProxy training soup:")
    for sp in soup:
        m = sp["factory"]()
        print(f"  - {sp['name']:<14}: {count_params(m):>10,} trainable params", flush=True)
        del m

    ckpt_path = "checkpoints/nwl1.pt"
    if "--skip-train" in sys.argv and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        editor = NWL1Editor(**ckpt["config"]).to(device)
        editor.load_state_dict(ckpt["state_dict"])
        editor.eval()
        train_hist = ckpt["train_hist"]
        print(f"\nLoaded existing {ckpt_path} ({train_hist['n_params']:,} params, train_sec={train_hist['train_sec']:.1f}s)", flush=True)
    else:
        editor, train_hist = train_nwl1_3stage(
            soup, device,
            stage_a_iters=140,
            stage_b_episodes=72,
            stage_c_episodes=48,
            unroll_steps=4,
            leap_horizon=6,
            lr_meta=1e-3,
            seed=42,
            verbose=True,
        )
        torch.save({
            "state_dict": editor.state_dict(),
            "n_params": train_hist["n_params"],
            "config": {"h_global": 32, "d_tensor": 80, "n_heads": 4, "h_mlp": 160, "h_micro": 12},
            "train_hist": train_hist,
        }, ckpt_path)
        print(f"\nSaved {ckpt_path} ({train_hist['n_params']:,} params, train_sec={train_hist['train_sec']:.1f}s)", flush=True)

    # 2. Zero-Shot Multi-Architecture Scaled Benchmarks (2 seeds each!)
    seeds = [101, 202]
    eval_suite = [
        {
            "name": "YOCO-Medium-13.5M",
            "model_fn": lambda: YOCOLanguageModel(vocab_size=shkspr["vocab_size"], dim=384, n_self=4, n_cross=4, n_heads=6),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 128, device, s),
            "steps": 120, "eval_every": 30, "adam_lr": 1e-3, "normuon_lr": 0.015,
            "methods": ["adamw", "normuon", "nwl1", "nwl1_leap"],
        },
        {
            "name": "SparseMoE-Large-14.4M",
            "model_fn": lambda: build_sparse_moe_large(vocab_size=shkspr["vocab_size"]),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "steps": 100, "eval_every": 25, "adam_lr": 1e-3, "normuon_lr": 0.015,
            "methods": ["adamw", "normuon", "nwl1", "nwl1_leap"],
        },
        {
            "name": "ResNetTiny-4.0M-CIFAR",
            "model_fn": lambda: ResNetTiny(num_classes=10),
            "make_fns": lambda s: make_cls_fns(cifar, 64, device, s, augment_flip=True),
            "steps": 120, "eval_every": 30, "adam_lr": 1.5e-3, "normuon_lr": 0.015,
            "methods": ["adamw", "normuon", "nwl1", "nwl1_leap"],
        },
        {
            "name": "WideConvAE-1.0M-MSE",
            "model_fn": lambda: WideConvAutoencoder(),
            "make_fns": lambda s: make_ae_3tuple(cifar, 64, device, s),
            "steps": 120, "eval_every": 30, "adam_lr": 2e-3, "normuon_lr": 0.015,
            "methods": ["adamw", "normuon", "nwl1"],
        },
    ]

    all_results = []
    for cfg in eval_suite:
        print(f"\n--- Zero-Shot Benchmark: {cfg['name']} ({cfg['steps']} steps x {len(seeds)} seeds) ---", flush=True)
        for meth in cfg["methods"]:
            runs = []
            for sd in seeds:
                r = run_single_eval(
                    cfg["name"], cfg["model_fn"], cfg["make_fns"], meth, editor, device,
                    num_steps=cfg["steps"], seed=sd, eval_every=cfg["eval_every"],
                    adam_lr=cfg["adam_lr"], normuon_lr=cfg["normuon_lr"],
                )
                runs.append(r)
                all_results.append(r)
            losses = [x["final"]["loss"] for x in runs]
            walls = [x["wall_sec"] for x in runs]
            extra = ""
            if runs[0]["final"].get("ppl") is not None:
                extra += f" ppl={np.mean([x['final']['ppl'] for x in runs]):.2f}"
            if runs[0]["final"].get("acc") is not None:
                extra += f" acc={100.0 * np.mean([x['final']['acc'] for x in runs]):.2f}%"
            if meth == "nwl1_leap":
                extra += f" leap_acc={100.0 * np.mean([x['leap_accept_rate'] for x in runs]):.1f}% alpha={np.mean([x['leap_mean_alpha'] for x in runs]):.2f}"
            print(
                f"  {meth:<12} | loss={np.mean(losses):.4f} ± {np.std(losses):.4f}{extra} | "
                f"wall={np.mean(walls):.2f}s ({np.mean([x['ms_per_step'] for x in runs]):.1f} ms/st)",
                flush=True,
            )

    summary = {
        "n_params": train_hist["n_params"],
        "train_sec": train_hist["train_sec"],
        "train_hist": train_hist,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "results": all_results,
    }
    with open("results/v4_nwl1/results_nwl1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Generate publication-grade comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=200)
    colors = {"adamw": "#4C72B0", "normuon": "#55A868", "nwl1": "#C44E52", "nwl1_leap": "#8172B3"}
    labels = {"adamw": "AdamW", "normuon": "NorMuon (Polar Express)", "nwl1": "NWL-1 (102K)", "nwl1_leap": "NWL-1 + BinSearch Leap"}

    for ax, cfg in zip(axes.flat, eval_suite):
        for meth in cfg["methods"]:
            sub = [r for r in all_results if r["task"] == cfg["name"] and r["method"] == meth]
            steps = [pt["step"] for pt in sub[0]["curve"]]
            ys = np.array([[pt["loss"] for pt in r["curve"]] for r in sub])
            mu, sd = ys.mean(axis=0), ys.std(axis=0)
            ax.plot(steps, mu, color=colors[meth], lw=2.0, label=labels[meth])
            ax.fill_between(steps, mu - sd, mu + sd, color=colors[meth], alpha=0.14)
        ax.set_title(cfg["name"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Validation Loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("NWL-1 (102K params) — Zero-Shot Multi-Architecture Benchmarks (Dense, Sparse MoE, Vision, MSE)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/v4_nwl1/fig_nwl1_zeroshot_suite.png", dpi=200)
    plt.close(fig)
    print("\nSaved results/v4_nwl1/results_nwl1_summary.json and fig_nwl1_zeroshot_suite.png", flush=True)


if __name__ == "__main__":
    main()
