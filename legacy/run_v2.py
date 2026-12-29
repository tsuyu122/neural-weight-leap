"""
Neural Weight Leap v2 — End-to-End Multi-Task & Wall-Clock Benchmark Suite
===========================================================================
Phase 1: Record multi-step leap trajectories (K=8) from 3 diverse small tasks:
  - FashionMNIST CompactCNN (207k, Cross-Entropy, Muon + AdamW)
  - FashionMNIST ConvAutoencoder (240k, MSE denoising loss, Muon)
  - TinyShakespeare Mini-YOCO (480k, Language Modeling CE+PPL, Muon)

Phase 2: Train ultra-lightweight HierarchicalLeapEditor (~39k params total):
  - MultiTask-LeapEditor (trained on all 3 objectives/architectures)
  - SingleTask-LeapEditor (ablation: trained ONLY on FashionMNIST CompactCNN)

Phase 3 & 4: Zero-Shot Transfer to LARGER & UNSEEN Models + TRUE Wall-Clock Benchmark:
  1. WideCNN (~1.5M) on FashionMNIST (7x scaled test classifier)
  2. ResNetTiny (~2.8M) on CIFAR-10 (13x larger, UNSEEN dataset & ResNet architecture)
  3. YOCO-Medium (~6.8M) on TinyShakespeare (14x larger modern decoder-decoder LM)
  4. Unseen-Seed CIFAR-10 Denoising Autoencoder (MSE objective transfer)

Compares: AdamW vs Muon+AdamW vs Muon+LinearLeap+Verify vs Muon+NeuralLeap+Verify (Multi & Single).
"""

import argparse
import json
import math
import os
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from nwl.models import (
    CompactCNN,
    ConvAutoencoder,
    ResNetTiny,
    WideCNN,
    YOCOLanguageModel,
    count_params,
)
from legacy.leap_runner import (
    record_leap_dataset_for_task,
    run_wallclock_benchmark,
    time_to_target,
    train_leap_editor,
)


# ==============================================================================
# Dataset Loaders (Preloaded in GPU VRAM for clean wall-clock measurement!)
# ==============================================================================

def load_fashion_mnist(data_dir: str, device: torch.device):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    tr = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tfm)
    te = datasets.FashionMNIST(data_dir, train=False, download=True, transform=tfm)
    X_tr = torch.stack([tr[i][0] for i in range(len(tr))])
    y_tr = torch.tensor([tr[i][1] for i in range(len(tr))], dtype=torch.long)
    X_te = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y_te = torch.tensor([te[i][1] for i in range(len(te))], dtype=torch.long).to(device)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(X_tr), generator=g)
    return {
        "train_X": X_tr[perm[1024:]].to(device),
        "train_y": y_tr[perm[1024:]].to(device),
        "probe_X": X_tr[perm[:512]].to(device),
        "probe_y": y_tr[perm[:512]].to(device),
        "val_X": X_te,
        "val_y": y_te,
    }


def load_cifar10(data_dir: str, device: torch.device):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    tr = datasets.CIFAR10(data_dir, train=True, download=True, transform=tfm)
    te = datasets.CIFAR10(data_dir, train=False, download=True, transform=tfm)
    X_tr = torch.stack([tr[i][0] for i in range(len(tr))])
    y_tr = torch.tensor([tr[i][1] for i in range(len(tr))], dtype=torch.long)
    X_te = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y_te = torch.tensor([te[i][1] for i in range(len(te))], dtype=torch.long).to(device)
    g = torch.Generator().manual_seed(1)
    perm = torch.randperm(len(X_tr), generator=g)
    return {
        "train_X": X_tr[perm[1024:]].to(device),
        "train_y": y_tr[perm[1024:]].to(device),
        "probe_X": X_tr[perm[:256]].to(device),
        "probe_y": y_tr[perm[:256]].to(device),
        "val_X": X_te[:4096],
        "val_y": y_te[:4096],
    }


def load_tiny_shakespeare(data_dir: str, device: torch.device):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "tinyshakespeare.txt")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        raw = f.read()
    # Byte-level tokens (vocab=256, zero tokenizer dependencies!)
    data = torch.tensor(list(raw), dtype=torch.long, device=device)
    n = len(data)
    n_train = int(n * 0.90)
    n_probe = int(n * 0.94)
    return {
        "train": data[:n_train],
        "probe": data[n_train:n_probe],
        "val": data[n_probe:],
        "vocab_size": 256,
    }


# ==============================================================================
# Task Helper Builders (Batch + Fast Probe + Full Val)
# ==============================================================================

def make_cls_fns(ds: dict, batch_size: int, device: torch.device, seed: int, augment_flip: bool = False):
    rng = torch.Generator(device=device).manual_seed(seed + 1000)
    n_tr = ds["train_X"].shape[0]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng, device=device)
        xb, yb = ds["train_X"][idx], ds["train_y"][idx]
        if augment_flip:
            flip_mask = torch.rand(xb.size(0), device=device) < 0.5
            xb = torch.where(flip_mask.view(-1, 1, 1, 1), xb.flip(-1), xb)
        return F.cross_entropy(model(xb), yb)

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(ds["probe_X"])
        return float(F.cross_entropy(logits.float(), ds["probe_y"]).item())

    @torch.no_grad()
    def val_fn(model: nn.Module) -> dict:
        model.eval()
        X, y = ds["val_X"], ds["val_y"]
        total_loss, total_corr = 0.0, 0
        for i in range(0, X.size(0), 512):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(X[i:i + 512])
            total_loss += float(F.cross_entropy(logits.float(), y[i:i + 512], reduction="sum").item())
            total_corr += int((logits.argmax(dim=1) == y[i:i + 512]).sum().item())
        loss = total_loss / X.size(0)
        return {"loss": loss, "ppl": math.exp(min(loss, 20.0)), "acc": total_corr / X.size(0)}

    return step_fn, probe_fn, val_fn


def make_ae_fns(ds: dict, batch_size: int, device: torch.device, seed: int):
    rng = torch.Generator(device=device).manual_seed(seed + 2000)
    n_tr = ds["train_X"].shape[0]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    # Fixed probe noise for deterministic MSE verify
    g_p = torch.Generator(device=device).manual_seed(42)
    probe_noisy = ds["probe_X"] + 0.35 * torch.randn(ds["probe_X"].shape, generator=g_p, device=device)

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng, device=device)
        clean = ds["train_X"][idx]
        noisy = clean + 0.35 * torch.randn_like(clean)
        return F.mse_loss(model(noisy), clean)

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(probe_noisy)
        return float(F.mse_loss(out.float(), ds["probe_X"]).item())

    return step_fn, probe_fn


def make_lm_fns(lm_ds: dict, batch_size: int, seq_len: int, device: torch.device, seed: int):
    rng = torch.Generator(device=device).manual_seed(seed + 3000)
    tr = lm_ds["train"]
    pr = lm_ds["probe"]
    va = lm_ds["val"]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    # Pre-build fixed probe & val batches for fast, zero-variance verification
    def build_fixed_batches(toks: torch.Tensor, n_seqs: int):
        stride = max(1, (len(toks) - seq_len - 1) // n_seqs)
        starts = [i * stride for i in range(n_seqs)]
        x = torch.stack([toks[s:s + seq_len] for s in starts])
        y = torch.stack([toks[s + 1:s + 1 + seq_len] for s in starts])
        return x, y

    probe_x, probe_y = build_fixed_batches(pr, 32)
    val_x, val_y = build_fixed_batches(va, 96)

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        starts = torch.randint(0, len(tr) - seq_len - 1, (batch_size,), generator=rng, device=device)
        offsets = torch.arange(seq_len + 1, device=device).unsqueeze(0)
        chunk = tr[starts.unsqueeze(1) + offsets]
        logits = model(chunk[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1))

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(probe_x)
        return float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), probe_y.reshape(-1)).item())

    @torch.no_grad()
    def val_fn(model: nn.Module) -> dict:
        model.eval()
        total_loss = 0.0
        n_chunks = 0
        for i in range(0, val_x.size(0), 32):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(val_x[i:i + 32])
            total_loss += float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), val_y[i:i + 32].reshape(-1)).item())
            n_chunks += 1
        loss = total_loss / n_chunks
        return {"loss": loss, "ppl": math.exp(min(loss, 20.0)), "acc": None}

    return step_fn, probe_fn, val_fn


# ==============================================================================
# Plotting Suite (Wall-Clock Loss/PPL Curves & Speedup Bars)
# ==============================================================================

def save_v2_plots(out_dir: str, bench_results: dict, editor_losses: dict):
    os.makedirs(out_dir, exist_ok=True)
    palette = {
        "AdamW": "#555555",
        "Muon+AdamW": "#1d3557",
        "Muon + LinearLeap": "#f4a261",
        "Muon + MultiTask-NeuralLeap": "#e63946",
        "Muon + SingleTask-NeuralLeap": "#2a9d8f",
    }

    # Fig 1: Wall-Clock Validation Loss across all 3 Scaled Benchmarks
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    bnames = list(bench_results.keys())
    for col, bname in enumerate(bnames):
        br = bench_results[bname]
        ax_t = axes[0, col]
        ax_s = axes[1, col]
        for r in br["runs"]:
            lbl = r["summary"]["label"]
            c = palette.get(lbl, "#6a4c93")
            lw = 2.4 if "MultiTask" in lbl else 1.8
            ls = "--" if lbl in ("AdamW", "Muon+AdamW") else "-"
            xs_t = [p["wall_sec"] for p in r["curve"]]
            xs_s = [p["real_steps"] for p in r["curve"]]
            ys = [p["val_loss"] for p in r["curve"]]
            ax_t.plot(xs_t, ys, color=c, lw=lw, ls=ls, label=lbl)
            ax_s.plot(xs_s, ys, color=c, lw=lw, ls=ls, label=lbl)
        if br.get("target_loss") is not None:
            ax_t.axhline(br["target_loss"], color="gray", ls=":", lw=1.3, label=f"Target={br['target_loss']:.3f}")
            ax_s.axhline(br["target_loss"], color="gray", ls=":", lw=1.3)
        ax_t.set_title(f"{bname}\n(Wall-Clock Seconds — lower/left is FASTER)", fontsize=10.5, fontweight="bold")
        ax_t.set_xlabel("Wall-Clock Time (s)")
        ax_t.set_ylabel("Validation Loss")
        ax_t.grid(True, alpha=0.25)
        ax_t.legend(fontsize=7.5)

        ax_s.set_title(f"{bname} — vs Real Grad Steps", fontsize=10.5, fontweight="bold")
        ax_s.set_xlabel("Real Backprop Steps")
        ax_s.set_ylabel("Validation Loss")
        ax_s.grid(True, alpha=0.25)
        ax_s.legend(fontsize=7.5)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_v2_wallclock_benchmarks.png"), dpi=140)
    plt.close(fig)

    # Fig 2: Editor Training Curves + Speedup Summary Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    for name, hist in editor_losses.items():
        arr = np.convolve(hist, np.ones(25) / 25.0, mode="valid")
        axes[0].plot(arr, lw=1.8, label=name)
    axes[0].set_title("HierarchicalLeapEditor Training Loss (K=8 step leap)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("SmoothL1(asinh) + 0.15*(1-cos)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    # Bar chart of time-to-target across benchmarks
    methods = ["AdamW", "Muon+AdamW", "Muon + LinearLeap", "Muon + MultiTask-NeuralLeap"]
    x = np.arange(len(bnames))
    w = 0.19
    for i, m in enumerate(methods):
        vals = []
        for bname in bnames:
            t_val = bench_results[bname]["time_to_target"].get(m)
            vals.append(t_val if t_val is not None else bench_results[bname]["time_budget_sec"])
        axes[1].bar(x + (i - 1.5) * w, vals, width=w, color=palette[m], label=m)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([b.split("(")[0].strip() for b in bnames], fontsize=9)
    axes[1].set_ylabel("Wall-Clock Seconds to Target Val Loss (lower=faster)")
    axes[1].set_title("Wall-Clock Time to Target Val Loss", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_v2_editor_and_speedup.png"), dpi=140)
    plt.close(fig)


# ==============================================================================
# Main Driver
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--out-dir", type=str, default="/content/results_v2")
    parser.add_argument("--leap-k", type=int, default=8)
    parser.add_argument("--leap-every-m", type=int, default=6)
    parser.add_argument("--editor-iters", type=int, default=2500)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()

    print("=" * 76, flush=True)
    print(f"NEURAL WEIGHT LEAP v2 | device={device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB | bf16={torch.cuda.is_bf16_supported()}", flush=True)
    print("=" * 76, flush=True)

    # Load all datasets
    fmnist = load_fashion_mnist(args.data_dir, device)
    cifar = load_cifar10(args.data_dir, device)
    shks = load_tiny_shakespeare(args.data_dir, device)
    print(f"Datasets ready: FashionMNIST, CIFAR-10, TinyShakespeare ({len(shks['train']):,} train tokens)", flush=True)

    # Print exact parameter counts
    m_small_cnn = CompactCNN()
    m_ae = ConvAutoencoder()
    m_mini_yoco = YOCOLanguageModel(vocab_size=256, dim=128, n_self=2, n_cross=2, n_heads=4, max_seq_len=128, window_size=48)
    m_wide_cnn = WideCNN()
    m_resnet = ResNetTiny()
    m_med_yoco = YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6, max_seq_len=192, window_size=64)
    print("\nModel Parameter Counts:", flush=True)
    print(f"  [Phase 1 Train] CompactCNN (FashionMNIST):   {count_params(m_small_cnn):>10,}", flush=True)
    print(f"  [Phase 1 Train] ConvAutoencoder (MSE):       {count_params(m_ae):>10,}", flush=True)
    print(f"  [Phase 1 Train] Mini-YOCO LM (Shakespeare):  {count_params(m_mini_yoco):>10,}", flush=True)
    print(f"  [Phase 3 Test ] WideCNN (FashionMNIST 7x):   {count_params(m_wide_cnn):>10,}", flush=True)
    print(f"  [Phase 3 Test ] ResNetTiny (CIFAR-10 13x):   {count_params(m_resnet):>10,}", flush=True)
    print(f"  [Phase 3 Test ] YOCO-Medium LM (14x):        {count_params(m_med_yoco):>10,}", flush=True)
    del m_small_cnn, m_ae, m_mini_yoco, m_wide_cnn, m_resnet, m_med_yoco

    # ==========================================================================
    # PHASE 1: Record Diverse Small Multi-Task Leap Trajectories (K=8)
    # ==========================================================================
    print("\n" + "=" * 76, flush=True)
    print(f"PHASE 1: Recording Multi-Task Leap Trajectories (leap_k={args.leap_k})", flush=True)
    print("=" * 76, flush=True)

    sf_cnn, pf_cnn, _ = make_cls_fns(fmnist, batch_size=256, device=device, seed=42)
    ds_cnn_muon = record_leap_dataset_for_task(
        "FMNIST-CNN-Muon", lambda: CompactCNN(), sf_cnn, pf_cnn, device,
        num_steps=300, leap_k=args.leap_k, use_muon=True, muon_lr=0.02, adam_lr=3e-3, seed=42,
    )
    sf_cnn2, pf_cnn2, _ = make_cls_fns(fmnist, batch_size=256, device=device, seed=43)
    ds_cnn_adam = record_leap_dataset_for_task(
        "FMNIST-CNN-AdamW", lambda: CompactCNN(), sf_cnn2, pf_cnn2, device,
        num_steps=300, leap_k=args.leap_k, use_muon=False, adam_lr=2.5e-3, seed=43,
    )
    sf_ae, pf_ae = make_ae_fns(fmnist, batch_size=256, device=device, seed=44)
    ds_ae_muon = record_leap_dataset_for_task(
        "FMNIST-AE-MSE", lambda: ConvAutoencoder(), sf_ae, pf_ae, device,
        num_steps=300, leap_k=args.leap_k, use_muon=True, muon_lr=0.02, adam_lr=3e-3, seed=44,
    )
    sf_lm, pf_lm, _ = make_lm_fns(shks, batch_size=64, seq_len=128, device=device, seed=45)
    ds_yoco_muon = record_leap_dataset_for_task(
        "MiniYOCO-LM-Muon",
        lambda: YOCOLanguageModel(vocab_size=256, dim=128, n_self=2, n_cross=2, n_heads=4, max_seq_len=128, window_size=48),
        sf_lm, pf_lm, device,
        num_steps=300, leap_k=args.leap_k, use_muon=True, muon_lr=0.025, adam_lr=3e-3, seed=45,
    )

    # ==========================================================================
    # PHASE 2: Train MultiTask & SingleTask HierarchicalLeapEditors
    # ==========================================================================
    print("\n" + "=" * 76, flush=True)
    print("PHASE 2: Training HierarchicalLeapEditors (VeLO-style, ~39k params)", flush=True)
    print("=" * 76, flush=True)

    ed_multi, hist_multi = train_leap_editor(
        "MultiTask-LeapEditor",
        [ds_cnn_muon, ds_cnn_adam, ds_ae_muon, ds_yoco_muon],
        device, iters=args.editor_iters, batch_size=8192, lr=3e-3, seed=7,
    )
    ed_single, hist_single = train_leap_editor(
        "SingleTask-LeapEditor",
        [ds_cnn_muon],
        device, iters=args.editor_iters, batch_size=8192, lr=3e-3, seed=8,
    )
    torch.save(ed_multi.state_dict(), os.path.join(args.out_dir, "multitask_leap_editor.pt"))

    # ==========================================================================
    # PHASE 3 & 4: Zero-Shot Transfer to LARGER Models + Wall-Clock Speedup!
    # ==========================================================================
    print("\n" + "=" * 76, flush=True)
    print("PHASE 3 & 4: Zero-Shot Scaled Benchmarks (Strict Wall-Clock Seconds!)", flush=True)
    print("=" * 76, flush=True)

    bench_configs = [
        {
            "name": "WideCNN 1.5M (FashionMNIST 7x)",
            "model_fn": lambda: WideCNN(),
            "make_fns": lambda: make_cls_fns(fmnist, batch_size=256, device=device, seed=999),
            "time_budget_sec": 22.0,
            "max_real_steps": 280,
            "eval_every": 10,
            "muon_lr": 0.02,
            "adam_lr": 2.5e-3,
        },
        {
            "name": "ResNetTiny 2.8M (CIFAR-10 UNSEEN)",
            "model_fn": lambda: ResNetTiny(),
            "make_fns": lambda: make_cls_fns(cifar, batch_size=256, device=device, seed=999, augment_flip=True),
            "time_budget_sec": 45.0,
            "max_real_steps": 320,
            "eval_every": 10,
            "muon_lr": 0.025,
            "adam_lr": 2.5e-3,
        },
        {
            "name": "YOCO-Medium 6.8M (Shakespeare 14x)",
            "model_fn": lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6, max_seq_len=192, window_size=64),
            "make_fns": lambda: make_lm_fns(shks, batch_size=32, seq_len=192, device=device, seed=999),
            "time_budget_sec": 50.0,
            "max_real_steps": 320,
            "eval_every": 10,
            "muon_lr": 0.02,
            "adam_lr": 2.5e-3,
        },
    ]

    bench_results = {}
    for cfg in bench_configs:
        print(f"\n--- Benchmark: {cfg['name']} (budget={cfg['time_budget_sec']}s, max_steps={cfg['max_real_steps']}) ---", flush=True)
        runs = []
        for label, mode, ed in [
            ("AdamW", "adamw", None),
            ("Muon+AdamW", "muon", None),
            ("Muon + LinearLeap", "muon_linear_leap", None),
            ("Muon + MultiTask-NeuralLeap", "muon_neural_leap", ed_multi),
            ("Muon + SingleTask-NeuralLeap", "muon_neural_leap", ed_single),
        ]:
            sf, pf, vf = cfg["make_fns"]()
            r = run_wallclock_benchmark(
                label=label,
                mode=mode,
                model_fn=cfg["model_fn"],
                step_batch_fn=sf,
                eval_probe_fn=pf,
                eval_val_fn=vf,
                device=device,
                time_budget_sec=cfg["time_budget_sec"],
                max_real_steps=cfg["max_real_steps"],
                eval_every_steps=cfg["eval_every"],
                muon_lr=cfg["muon_lr"],
                adam_lr=cfg["adam_lr"],
                leap_every_m=args.leap_every_m,
                leap_k=args.leap_k,
                editor=ed,
                seed=999,
            )
            runs.append(r)

        # Fair target val_loss: 95% of Muon+AdamW's improvement (achievable by all strong methods!)
        muon_run = runs[1]
        s0 = muon_run["summary"]["start_val_loss"]
        sb = muon_run["summary"]["best_val_loss"]
        target_loss = round(sb + 0.05 * (s0 - sb), 4)

        ttt = {r["summary"]["label"]: time_to_target(r["curve"], target_loss) for r in runs}
        print(f"  >> Time-to-Target (val_loss <= {target_loss:.4f}): {ttt}", flush=True)

        bench_results[cfg["name"]] = {
            "time_budget_sec": cfg["time_budget_sec"],
            "target_loss": target_loss,
            "time_to_target": ttt,
            "runs": runs,
        }

    # Save summary + plots
    summary = {
        "config": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "bf16": torch.cuda.is_bf16_supported() if device.type == "cuda" else False,
            "leap_k": args.leap_k,
            "leap_every_m": args.leap_every_m,
            "editor_params": count_params(ed_multi),
            "editor_iters": args.editor_iters,
            "elapsed_sec": round(time.time() - t_all, 2),
        },
        "phase1_recordings": {
            d["task"]: {"samples": int(d["y"].numel()), "start_loss": d["start_loss"], "final_loss": d["final_loss"]}
            for d in [ds_cnn_muon, ds_cnn_adam, ds_ae_muon, ds_yoco_muon]
        },
        "benchmarks": {
            bname: {
                "target_loss": b["target_loss"],
                "time_to_target": b["time_to_target"],
                "summaries": [r["summary"] for r in b["runs"]],
            }
            for bname, b in bench_results.items()
        },
    }
    with open(os.path.join(args.out_dir, "results_v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out_dir, "results_v2_full.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "bench_results": bench_results}, f)

    save_v2_plots(args.out_dir, bench_results, {"MultiTask-LeapEditor": hist_multi, "SingleTask-LeapEditor": hist_single})

    print("\n" + "=" * 76, flush=True)
    print(f"ALL V2 BENCHMARKS DONE in {time.time()-t_all:.1f}s!", flush=True)
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
