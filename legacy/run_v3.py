"""
Neural Weight Leap v3 — Final Scientific Proof & Scaling Curve Suite
====================================================================
Runs all 4 phases on GPU:
  Phase 1: Record compact multi-task leap trajectories (CompactCNN CE, ConvAE MSE, Mini-YOCO LM)
  Phase 2: 2-Stage Training (Imitation + Differentiable Meta-Loss) of:
             - NeuralOpt-Pure   (~25k params, gradients + EMAs + loss features, NO AdamW/Muon)
             - NeuralOpt-Muon   (~25k params, adds Newton-Schulz orthogonalized direction)
             - Meta-Leap+Verify (~25k params, gradient-free K=8 leap trained on post-leap val_loss)
  Phase 3: Zero-Shot Multi-Seed (3 seeds: 101, 202, 303) Benchmarks on LARGER & UNSEEN targets:
             - WideCNN 1.5M       (FashionMNIST CE, 7x)
             - ResNetTiny 4.0M    (CIFAR-10 CE, unseen dataset & arch, 19x)
             - YOCO-Medium 13.5M  (TinyShakespeare LM, 65x)
             - WideConvAE 1.0M    (CIFAR-10 Denoising MSE, unseen dataset & objective)
  Phase 4: Scaling & Stability Curve (207k -> 804k -> 1.52M -> 4.02M -> 13.55M -> 35.0M)
             + Power-law projection to 100M / 1B / 7B + layer curvature diagnostics.

Outputs:
  - 6 publication-grade 200-DPI figures (fig1..fig6)
  - results_v3_summary.json & tables_summary.csv
  - legacy/checkpoints/{neural_opt_pure,neural_opt_muon,meta_leap_editor}.pt (~110 KB each)
"""

import argparse
import csv
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from legacy.editor import (
    GlobalLossTracker,
    HierarchicalLeapEditor,
    M_HIST,
    OnlineTrajectoryState,
    finetune_leap_with_meta_loss,
)
from legacy.leap_runner import (
    cuda_sync,
    record_leap_dataset_for_task,
    train_leap_editor,
)
from nwl.models import (
    CompactCNN,
    ConvAutoencoder,
    ResNetTiny,
    WideCNN,
    WideConvAutoencoder,
    YOCOLanguageModel,
    build_yoco_large_probe,
    count_params,
)
from legacy.muon import MuonAdamW, build_muon_optimizer
from legacy.neural_opt import (
    HierarchicalNeuralOptimizer,
    LiveNeuralOptimizer,
    train_neural_optimizer_2stage,
)
from nwl.datasets import load_cifar10, load_fashion_mnist, load_tiny_shakespeare, make_ae_fns, make_cls_fns, make_lm_fns


# ==============================================================================
# Functional Loss Builders (for Stage-B Differentiable Meta-Training!)
# ==============================================================================

def make_functional_cls_val_fn(ds: dict, batch_size: int = 128, seed: int = 0):
    rng = torch.Generator(device=ds["probe_X"].device).manual_seed(seed + 900)
    n_p = ds["probe_X"].shape[0]

    def val_fn(model: nn.Module, params_override: Optional[dict] = None) -> torch.Tensor:
        idx = torch.randint(0, n_p, (batch_size,), generator=rng, device=ds["probe_X"].device)
        xb, yb = ds["probe_X"][idx], ds["probe_y"][idx]
        if params_override is not None:
            logits = functional_call(model, params_override, (xb,))
        else:
            logits = model(xb)
        return F.cross_entropy(logits, yb)

    return val_fn


def make_functional_ae_val_fn(ds: dict, batch_size: int = 128, seed: int = 0):
    device = ds["probe_X"].device
    rng = torch.Generator(device=device).manual_seed(seed + 950)
    n_p = ds["probe_X"].shape[0]

    def val_fn(model: nn.Module, params_override: Optional[dict] = None) -> torch.Tensor:
        idx = torch.randint(0, n_p, (batch_size,), generator=rng, device=device)
        clean = ds["probe_X"][idx]
        noisy = clean + 0.35 * torch.randn_like(clean)
        if params_override is not None:
            out = functional_call(model, params_override, (noisy,))
        else:
            out = model(noisy)
        return F.mse_loss(out, clean)

    return val_fn


def make_rgb_ae_fns(ds: dict, batch_size: int, device: torch.device, seed: int):
    rng = torch.Generator(device=device).manual_seed(seed + 4000)
    n_tr = ds["train_X"].shape[0]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    g_p = torch.Generator(device=device).manual_seed(77)
    probe_noisy = ds["probe_X"] + 0.35 * torch.randn(ds["probe_X"].shape, generator=g_p, device=device)
    g_v = torch.Generator(device=device).manual_seed(88)
    val_X = ds["val_X"][:1024]
    val_noisy = val_X + 0.35 * torch.randn(val_X.shape, generator=g_v, device=device)

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng, device=device)
        clean = ds["train_X"][idx]
        noisy = clean + 0.35 * torch.randn_like(clean)
        return F.mse_loss(model(noisy), clean)

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            return float(F.mse_loss(model(probe_noisy).float(), ds["probe_X"]).item())

    @torch.no_grad()
    def val_fn(model: nn.Module) -> dict:
        model.eval()
        total = 0.0
        for i in range(0, val_X.size(0), 256):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(val_noisy[i:i + 256])
            total += float(F.mse_loss(out.float(), val_X[i:i + 256], reduction="sum").item())
        loss = total / val_X.numel()
        return {"loss": loss, "ppl": math.exp(min(loss, 20.0)), "acc": None}

    return step_fn, probe_fn, val_fn


# ==============================================================================
# Unified Zero-Shot Benchmark Runner (Wall-Clock + Steps + Curvature)
# ==============================================================================

def run_v3_single(
    label: str,
    method: str,      # "adamw", "muon", "neural_pure", "neural_muon", "muon_meta_leap"
    model_fn,
    step_batch_fn,
    fast_probe_fn,
    eval_val_fn,
    device: torch.device,
    time_budget_sec: float,
    max_real_steps: int,
    eval_every_steps: int,
    muon_lr: float,
    adam_lr: float,
    seed: int,
    neural_editor: Optional[HierarchicalNeuralOptimizer] = None,
    leap_editor: Optional[HierarchicalLeapEditor] = None,
    leap_every_m: int = 8,
    leap_k: int = 8,
    record_curvature: bool = False,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_fn().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    opt = None
    live_nopt = None
    traj_state = None
    loss_tracker = None

    if method == "adamw":
        opt = torch.optim.AdamW(params, lr=adam_lr, weight_decay=1e-4)
    elif method in ("muon", "muon_meta_leap"):
        opt = build_muon_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr)
        if method == "muon_meta_leap":
            traj_state = OnlineTrajectoryState(model, device)
            loss_tracker = GlobalLossTracker(leap_k=leap_k)
            leap_editor.eval()
    elif method in ("neural_pure", "neural_muon"):
        neural_editor.eval()
        live_nopt = LiveNeuralOptimizer(model, neural_editor, device)
    else:
        raise ValueError(f"Unknown method: {method}")

    init_val = eval_val_fn(model)
    curve = [{
        "wall_sec": 0.0,
        "real_steps": 0,
        "val_loss": init_val["loss"],
        "val_ppl": init_val.get("ppl", math.exp(min(init_val["loss"], 20.0))),
        "val_acc": init_val.get("acc", None),
    }]

    wall_sec = 0.0
    leap_time_sec = 0.0
    real_steps = 0
    leaps_attempted = 0
    leaps_accepted = 0
    scale_mult = 0.5
    curv_accum = None
    curv_count = 0

    _ = fast_probe_fn(model)
    cuda_sync(device)

    while real_steps < max_real_steps and wall_sec < time_budget_sec:
        cuda_sync(device)
        t_s = time.perf_counter()

        if method == "muon_meta_leap":
            prev_p = [p.detach().reshape(-1).float().clone() for p in params]

        model.train()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = step_batch_fn(model, real_steps)
        lv = float(loss.item())

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if opt is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                inv_scale = 1.0 / max(scaler.get_scale(), 1e-12)
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                has_inf = any(
                    (p.grad is not None and not torch.isfinite(p.grad).all())
                    for p in params
                )
                scaler.update()
                if not has_inf:
                    _, cos_list = live_nopt.step(lv, use_amp=use_amp)
                else:
                    cos_list = []
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if opt is not None:
                opt.step()
            else:
                _, cos_list = live_nopt.step(lv, use_amp=use_amp)

        if method == "muon_meta_leap":
            g_dw_n, g_w_n = traj_state.update(params, prev_p)

        if record_curvature and live_nopt is not None and real_steps >= 2:
            if curv_accum is None:
                curv_accum = np.array(cos_list, dtype=np.float64)
            else:
                curv_accum += np.array(cos_list, dtype=np.float64)
            curv_count += 1

        cuda_sync(device)
        wall_sec += (time.perf_counter() - t_s)
        real_steps += 1

        # Meta-Leap+Verify (gradient-free jump!)
        if method == "muon_meta_leap" and real_steps >= max(M_HIST, leap_every_m) and (real_steps % leap_every_m == 0):
            cuda_sync(device)
            t_l = time.perf_counter()
            leaps_attempted += 1
            pre_loss = fast_probe_fn(model)
            g_feat = loss_tracker.update_and_get_features(pre_loss, g_dw_n, g_w_n, device)
            leaps = traj_state.predict_leap(leap_editor, model, g_feat, use_amp=use_amp)
            saved_w = [p.detach().clone() for p in params]
            accepted = False
            with torch.no_grad():
                for mult in (1.0, 0.4):
                    alpha = mult * scale_mult
                    for p, sw, lp in zip(params, saved_w, leaps):
                        p.copy_(sw + alpha * lp)
                    cl = fast_probe_fn(model)
                    if math.isfinite(cl) and cl < pre_loss - 1e-4:
                        accepted = True
                        break
                if not accepted:
                    for p, sw in zip(params, saved_w):
                        p.copy_(sw)
                    scale_mult = max(scale_mult * 0.75, 0.05)
                else:
                    leaps_accepted += 1
                    scale_mult = min(scale_mult * 1.15, 1.5)
                    opt.damp_momentum(0.90)
            loss_tracker.record_leap_outcome(accepted)
            cuda_sync(device)
            dt_l = time.perf_counter() - t_l
            leap_time_sec += dt_l
            wall_sec += dt_l

        if real_steps % eval_every_steps == 0 or real_steps == max_real_steps or wall_sec >= time_budget_sec:
            v = eval_val_fn(model)
            curve.append({
                "wall_sec": round(wall_sec, 4),
                "real_steps": real_steps,
                "val_loss": v["loss"],
                "val_ppl": v.get("ppl", math.exp(min(v["loss"], 20.0))),
                "val_acc": v.get("acc", None),
            })

    best_pt = min(curve, key=lambda c: c["val_loss"])
    acc_rate = (leaps_accepted / leaps_attempted) if leaps_attempted > 0 else 0.0
    out = {
        "label": label,
        "method": method,
        "seed": seed,
        "wall_sec": round(wall_sec, 3),
        "leap_overhead_pct": round(100.0 * leap_time_sec / max(wall_sec, 1e-6), 2),
        "real_steps": real_steps,
        "leaps_attempted": leaps_attempted,
        "leaps_accepted": leaps_accepted,
        "accept_rate": round(acc_rate, 4),
        "best_val_loss": best_pt["val_loss"],
        "best_val_ppl": best_pt["val_ppl"],
        "best_val_acc": max((c["val_acc"] for c in curve if c["val_acc"] is not None), default=None),
        "curve": curve,
    }
    if record_curvature and curv_accum is not None and curv_count > 0:
        out["layer_curvature"] = (curv_accum / curv_count).tolist()
    return out


# ==============================================================================
# Phase 4: Scaling Curve Micro-Benchmark (207k -> 35M + Power-Law Projection!)
# ==============================================================================

def measure_scaling_curve(
    device: torch.device,
    ed_pure: HierarchicalNeuralOptimizer,
    ed_muon: HierarchicalNeuralOptimizer,
) -> dict:
    print("\n" + "=" * 76, flush=True)
    print("PHASE 4: Scaling Curve Micro-Benchmark (207k -> 35M + Power-Law Fit)", flush=True)
    print("=" * 76, flush=True)

    specs = [
        ("CompactCNN (207k)", lambda: CompactCNN(), lambda d: (torch.randn(64, 1, 28, 28, device=d), "cls")),
        ("Mini-YOCO (804k)", lambda: YOCOLanguageModel(256, 128, 2, 2, 4, 128, 48), lambda d: (torch.randint(0, 256, (16, 128), device=d), "lm")),
        ("WideCNN (1.5M)", lambda: WideCNN(), lambda d: (torch.randn(64, 1, 28, 28, device=d), "cls")),
        ("ResNetTiny (4.0M)", lambda: ResNetTiny(), lambda d: (torch.randn(64, 3, 32, 32, device=d), "cls")),
        ("YOCO-Medium (13.5M)", lambda: YOCOLanguageModel(256, 384, 4, 4, 6, 192, 64), lambda d: (torch.randint(0, 256, (16, 192), device=d), "lm")),
        ("YOCO-Large (35M)", lambda: build_yoco_large_probe(), lambda d: (torch.randint(0, 256, (8, 192), device=d), "lm")),
    ]

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    ed_pure.eval()
    ed_muon.eval()

    points = []
    for name, m_fn, x_fn in specs:
        torch.cuda.empty_cache() if device.type == "cuda" else None
        m = m_fn().to(device)
        P = count_params(m)
        x, kind = x_fn(device)
        target = torch.randint(0, 10, (x.size(0),), device=device) if kind == "cls" else torch.randint(0, 256, x.shape, device=device)

        def fwd_bwd():
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = m(x)
                loss = F.cross_entropy(out, target) if kind == "cls" else F.cross_entropy(out.reshape(-1, out.size(-1)), target.reshape(-1))
            loss.backward()
            return float(loss.item())

        def bench_fn(fn, n_warm=4, n_iters=14):
            for _ in range(n_warm):
                fn()
            cuda_sync(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                fn()
            cuda_sync(device)
            return 1000.0 * (time.perf_counter() - t0) / n_iters

        # 1) Measure forward+backward time
        t_fb = bench_fn(fwd_bwd)

        # Populate grads once for optimizer-only step timing
        lv = fwd_bwd()
        opt_adam = torch.optim.AdamW(m.parameters(), lr=2e-3)
        t_adam = bench_fn(lambda: opt_adam.step())

        opt_muon = build_muon_optimizer(m, muon_lr=0.02, adam_lr=3e-3)
        t_muon = bench_fn(lambda: opt_muon.step())

        live_pure = LiveNeuralOptimizer(m, ed_pure, device)
        t_npure = bench_fn(lambda: live_pure.step(lv, use_amp=use_amp))

        live_muon = LiveNeuralOptimizer(m, ed_muon, device)
        t_nmuon = bench_fn(lambda: live_muon.step(lv, use_amp=use_amp))

        # Overhead relative to full step (fwd+bwd + opt)
        oh_npure_pct = 100.0 * (t_npure - t_adam) / max(t_fb + t_adam, 1e-6)
        oh_nmuon_pct = 100.0 * (t_nmuon - t_muon) / max(t_fb + t_muon, 1e-6)
        vram_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        pt = {
            "name": name,
            "params": P,
            "fwd_bwd_ms": round(t_fb, 3),
            "adamw_ms": round(t_adam, 3),
            "muon_ms": round(t_muon, 3),
            "neural_pure_ms": round(t_npure, 3),
            "neural_muon_ms": round(t_nmuon, 3),
            "overhead_pure_vs_adam_pct": round(oh_npure_pct, 2),
            "overhead_nmuon_vs_muon_pct": round(oh_nmuon_pct, 2),
            "peak_vram_mb": round(vram_mb, 1),
        }
        points.append(pt)
        print(
            f"  [{name:20s} | {P/1e6:5.2f}M] fwd+bwd={t_fb:6.2f}ms | AdamW={t_adam:5.2f}ms | "
            f"Muon={t_muon:5.2f}ms | NeuralPure={t_npure:5.2f}ms | NeuralMuon={t_nmuon:5.2f}ms | "
            f"Δoverhead={oh_nmuon_pct:+5.1f}%",
            flush=True,
        )
        del m, opt_adam, opt_muon, live_pure, live_muon

    # Fit power-law log10(t) = b * log10(P) + a on measured points
    logP = np.array([math.log10(p["params"]) for p in points])

    def fit_pl(key: str):
        logy = np.array([math.log10(max(p[key], 1e-4)) for p in points])
        b, a = np.polyfit(logP, logy, 1)
        pred = b * logP + a
        ss_res = float(((logy - pred) ** 2).sum())
        ss_tot = float(((logy - logy.mean()) ** 2).sum()) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        return {"slope_b": round(float(b), 4), "intercept_a": round(float(a), 4), "r2": round(float(r2), 4)}

    fits = {
        "fwd_bwd": fit_pl("fwd_bwd_ms"),
        "adamw": fit_pl("adamw_ms"),
        "muon": fit_pl("muon_ms"),
        "neural_pure": fit_pl("neural_pure_ms"),
        "neural_muon": fit_pl("neural_muon_ms"),
    }

    projections = []
    for P_proj, lbl in [(1e8, "100M"), (1e9, "1B"), (7e9, "7B")]:
        lp = math.log10(P_proj)
        vals = {k: 10 ** (f["slope_b"] * lp + f["intercept_a"]) for k, f in fits.items()}
        oh_np = 100.0 * (vals["neural_pure"] - vals["adamw"]) / max(vals["fwd_bwd"] + vals["adamw"], 1e-6)
        oh_nm = 100.0 * (vals["neural_muon"] - vals["muon"]) / max(vals["fwd_bwd"] + vals["muon"], 1e-6)
        projections.append({
            "label": lbl,
            "params": int(P_proj),
            **{f"{k}_ms": round(v, 2) for k, v in vals.items()},
            "proj_overhead_pure_vs_adam_pct": round(oh_np, 2),
            "proj_overhead_nmuon_vs_muon_pct": round(oh_nm, 2),
        })
        print(
            f"  [PROJECTION {lbl:4s}] fwd+bwd={vals['fwd_bwd']:7.1f}ms | NeuralMuon={vals['neural_muon']:6.1f}ms | "
            f"proj_overhead_vs_Muon={oh_nm:+5.1f}%",
            flush=True,
        )

    return {"measured": points, "power_law_fits": fits, "projections": projections}


# ==============================================================================
# Publication-Grade Plotting Suite (6 Figures @ 200 DPI!)
# ==============================================================================

def save_all_v3_figures(
    out_dir: str,
    bench_agg: dict,
    scaling: dict,
    meta_ablation: dict,
    curvature_data: dict,
):
    os.makedirs(out_dir, exist_ok=True)
    colors = {
        "AdamW": "#666666",
        "Muon+AdamW": "#1d3557",
        "NeuralOpt-Pure": "#2a9d8f",
        "NeuralOpt-Muon": "#e63946",
        "Muon + Meta-Leap": "#f4a261",
    }
    bnames = list(bench_agg.keys())

    def plot_grid(x_key: str, xlabel: str, fname: str, title_prefix: str):
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
        axes_f = axes.flatten()
        for i, bname in enumerate(bnames):
            ax = axes_f[i]
            for lbl, mdata in bench_agg[bname].items():
                runs = mdata["runs"]
                # Common interpolation grid across the 3 seeds
                x_max = min(r["curve"][-1][x_key] for r in runs)
                grid = np.linspace(0, x_max, 60)
                ys = np.stack([
                    np.interp(grid, [p[x_key] for p in r["curve"]], [p["val_loss"] for p in r["curve"]])
                    for r in runs
                ])
                mean = ys.mean(axis=0)
                std = ys.std(axis=0)
                c = colors.get(lbl, "#6a4c93")
                ls = "--" if lbl in ("AdamW", "Muon+AdamW") else "-"
                lw = 2.3 if "NeuralOpt" in lbl else 1.8
                ax.plot(grid, mean, color=c, ls=ls, lw=lw, label=f"{lbl} ({mdata['best_loss_mean']:.3f}±{mdata['best_loss_std']:.3f})")
                ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.14)
            ax.set_title(f"{title_prefix}: {bname}", fontsize=11, fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Validation Loss (mean ± std, 3 seeds)")
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=200)
        plt.close(fig)

    plot_grid("wall_sec", "Wall-Clock Time (seconds)", "fig1_v3_zeroshot_wallclock.png", "Zero-Shot Wall-Clock")
    plot_grid("real_steps", "Real Backprop Steps", "fig2_v3_zeroshot_steps.png", "Zero-Shot Step Efficiency")

    # Fig 3: Scaling Curve (207k -> 35M measured + 100M / 1B / 7B power-law!)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    pts = scaling["measured"]
    proj = scaling["projections"]
    Ps = np.array([p["params"] for p in pts])
    Ps_all = np.array([p["params"] for p in pts] + [p["params"] for p in proj])

    for key, lbl, c, ls in [
        ("fwd_bwd_ms", "Target fwd+bwd", "#222222", "-"),
        ("adamw_ms", "AdamW step", "#666666", "--"),
        ("muon_ms", "Muon+AdamW step", "#1d3557", "--"),
        ("neural_pure_ms", "NeuralOpt-Pure (25k)", "#2a9d8f", "-"),
        ("neural_muon_ms", "NeuralOpt-Muon (25k)", "#e63946", "-"),
    ]:
        ys = np.array([p[key] for p in pts])
        fit_k = key.replace("_ms", "")
        fit = scaling["power_law_fits"][fit_k]
        ys_fit = 10 ** (fit["slope_b"] * np.log10(Ps_all) + fit["intercept_a"])
        axes[0].loglog(Ps, ys, "o", color=c, ms=6.5)
        axes[0].loglog(Ps_all, ys_fit, ls, color=c, lw=1.7, alpha=0.85, label=f"{lbl} (b={fit['slope_b']:.2f}, R²={fit['r2']:.3f})")
    axes[0].axvline(35e6, color="gray", ls=":", lw=1.4, label="Measured / Projected")
    axes[0].set_title("Scaling Curve: Time per Step (207k → 35M → 7B)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Target Model Parameters (log scale)")
    axes[0].set_ylabel("Latency per Step (ms, log scale)")
    axes[0].grid(True, which="both", alpha=0.22)
    axes[0].legend(fontsize=7.5)

    # Right panel: Relative overhead % vs target size
    oh_m = [p["overhead_nmuon_vs_muon_pct"] for p in pts]
    oh_p = [p["overhead_pure_vs_adam_pct"] for p in pts]
    oh_m_proj = [p["proj_overhead_nmuon_vs_muon_pct"] for p in proj]
    oh_p_proj = [p["proj_overhead_pure_vs_adam_pct"] for p in proj]
    axes[1].semilogx(Ps, oh_m, "o-", color="#e63946", lw=2.0, label="NeuralOpt-Muon vs Muon (measured)")
    axes[1].semilogx(Ps, oh_p, "s-", color="#2a9d8f", lw=2.0, label="NeuralOpt-Pure vs AdamW (measured)")
    axes[1].semilogx([p["params"] for p in proj], oh_m_proj, "o--", color="#e63946", alpha=0.7, label="NeuralOpt-Muon (power-law proj)")
    axes[1].semilogx([p["params"] for p in proj], oh_p_proj, "s--", color="#2a9d8f", alpha=0.7, label="NeuralOpt-Pure (power-law proj)")
    axes[1].axhline(0, color="black", lw=1.0, ls=":")
    axes[1].axvline(35e6, color="gray", ls=":", lw=1.4)
    axes[1].set_title("Relative Step Overhead (%) vs Model Scale", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Target Model Parameters (log scale)")
    axes[1].set_ylabel("Extra Time vs Baseline Step (%)")
    axes[1].grid(True, which="both", alpha=0.22)
    axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_v3_scaling_curve.png"), dpi=200)
    plt.close(fig)

    # Fig 4: Stability vs Scale (Ratio NeuralOpt / Baseline & Seed Variance)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))
    scale_labels = ["WideConvAE\n(1.0M MSE)", "WideCNN\n(1.5M CE)", "ResNetTiny\n(4.0M CIFAR)", "YOCO-Med\n(13.5M LM)"]
    scale_order = [bnames[3], bnames[0], bnames[1], bnames[2]]
    xs = np.arange(len(scale_order))
    r_np_adam = [bench_agg[b]["NeuralOpt-Pure"]["best_loss_mean"] / bench_agg[b]["AdamW"]["best_loss_mean"] for b in scale_order]
    r_nm_muon = [bench_agg[b]["NeuralOpt-Muon"]["best_loss_mean"] / bench_agg[b]["Muon+AdamW"]["best_loss_mean"] for b in scale_order]
    axes[0].plot(xs, r_np_adam, "o-", color="#2a9d8f", lw=2.2, ms=7, label="NeuralOpt-Pure / AdamW (<1.0 = beats AdamW)")
    axes[0].plot(xs, r_nm_muon, "s-", color="#e63946", lw=2.2, ms=7, label="NeuralOpt-Muon / Muon (<1.0 = beats Muon)")
    axes[0].axhline(1.0, color="black", ls="--", lw=1.2)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(scale_labels, fontsize=9)
    axes[0].set_ylabel("Best Val Loss Ratio (lower = better)")
    axes[0].set_title("Zero-Shot Quality Ratio vs Model Scale & Objective", fontsize=11, fontweight="bold")
    axes[0].grid(True, alpha=0.25); axes[0].legend(fontsize=8.5)

    stds_nm = [bench_agg[b]["NeuralOpt-Muon"]["best_loss_std"] for b in scale_order]
    stds_mu = [bench_agg[b]["Muon+AdamW"]["best_loss_std"] for b in scale_order]
    stds_np = [bench_agg[b]["NeuralOpt-Pure"]["best_loss_std"] for b in scale_order]
    w = 0.25
    axes[1].bar(xs - w, stds_mu, width=w, color="#1d3557", label="Muon+AdamW std")
    axes[1].bar(xs, stds_nm, width=w, color="#e63946", label="NeuralOpt-Muon std")
    axes[1].bar(xs + w, stds_np, width=w, color="#2a9d8f", label="NeuralOpt-Pure std")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(scale_labels, fontsize=9)
    axes[1].set_ylabel("Cross-Seed Std Dev of Best Val Loss")
    axes[1].set_title("Training Stability (3-Seed Variance) vs Scale", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.25); axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_v3_stability_vs_scale.png"), dpi=200)
    plt.close(fig)

    # Fig 5: Meta-Loss Ablation (Imitation vs Direct Post-Leap/Unrolled Meta-Loss)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    if meta_ablation.get("leap_meta_gains"):
        arr = np.array(meta_ablation["leap_meta_gains"])
        axes[0].plot(arr, alpha=0.35, color="#f4a261", lw=1.0)
        if len(arr) >= 5:
            sm = np.convolve(arr, np.ones(5) / 5.0, mode="valid")
            axes[0].plot(np.arange(4, len(arr)), sm, color="#e63946", lw=2.2, label="Smoothed Δval_loss post-leap")
        axes[0].axhline(0.0, color="black", ls="--", lw=1.2, label="Zero gain line")
        axes[0].set_title("Stage-B Meta-Leap Fine-Tuning (Post-Leap Δval_loss)", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("Meta Iteration"); axes[0].set_ylabel("L_val(W + ΔW_leap) - L_val(W)")
        axes[0].grid(True, alpha=0.25); axes[0].legend(fontsize=8)

    if meta_ablation.get("nopt_muon_meta_gains"):
        arr2 = np.array(meta_ablation["nopt_muon_meta_gains"])
        arr1 = np.array(meta_ablation.get("nopt_pure_meta_gains", []))
        axes[1].plot(arr2, color="#e63946", lw=1.8, alpha=0.85, label="NeuralOpt-Muon (3-step unroll Δval)")
        if len(arr1) > 0:
            axes[1].plot(arr1, color="#2a9d8f", lw=1.8, alpha=0.85, label="NeuralOpt-Pure (3-step unroll Δval)")
        axes[1].axhline(0.0, color="black", ls="--", lw=1.2)
        axes[1].set_title("Stage-B NeuralOpt Meta-Training (3-Step Unroll Δval_loss)", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("Meta Iteration"); axes[1].set_ylabel("Δval_loss after 3 Neural Updates")
        axes[1].grid(True, alpha=0.25); axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_v3_metaloss_ablation.png"), dpi=200)
    plt.close(fig)

    # Fig 6: Layer Curvature Diagnostic (cos(ΔW_t, ΔW_{t-1}) vs Relative Depth)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for lbl, curv in curvature_data.items():
        depths = np.linspace(0.0, 1.0, len(curv))
        ax.plot(depths, curv, "o-", lw=1.9, ms=4.5, alpha=0.9, label=lbl)
    ax.axhline(0.0, color="gray", ls=":", lw=1.2)
    ax.set_title("Layer Trajectory Curvature: Mean cos(ΔW_t, ΔW_{t-1}) vs Network Depth", fontsize=11, fontweight="bold")
    ax.set_xlabel("Relative Layer Depth (0 = input, 1 = output head)")
    ax.set_ylabel("Mean Consecutive Update Cosine Similarity")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_v3_layer_curvature.png"), dpi=200)
    plt.close(fig)


# ==============================================================================
# Main Driver
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.environ.get("NWL_DATA_DIR", "data"))
    parser.add_argument("--out-dir", type=str, default="./legacy/results/v3_scientific_proof")
    parser.add_argument("--ckpt-dir", type=str, default="./legacy/checkpoints")
    parser.add_argument("--seeds", type=str, default="101,202,303")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()

    print("=" * 78, flush=True)
    print(f"NEURAL WEIGHT LEAP v3 — FINAL SCIENTIFIC PROOF | {device} | seeds={seeds}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB | bf16={torch.cuda.is_bf16_supported()}", flush=True)
    print("=" * 78, flush=True)

    fmnist = load_fashion_mnist(args.data_dir, device)
    cifar = load_cifar10(args.data_dir, device)
    shks = load_tiny_shakespeare(args.data_dir, device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    # ------------------------------------------------------------------
    # PHASE 1: Record Small Multi-Task Trajectories (for Meta-Leap)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("PHASE 1: Recording Multi-Task Leap Trajectories (K=8)", flush=True)
    print("=" * 78, flush=True)
    sf_c, pf_c, _ = make_cls_fns(fmnist, 256, device, 42)
    ds_cnn = record_leap_dataset_for_task("FMNIST-CNN-Muon", lambda: CompactCNN(), sf_c, pf_c, device, num_steps=220, leap_k=8, use_muon=True, seed=42)
    sf_ae, pf_ae = make_ae_fns(fmnist, 256, device, 44)
    ds_ae = record_leap_dataset_for_task("FMNIST-AE-MSE", lambda: ConvAutoencoder(), sf_ae, pf_ae, device, num_steps=220, leap_k=8, use_muon=True, seed=44)
    sf_lm, pf_lm, _ = make_lm_fns(shks, 64, 128, device, 45)
    ds_yoco = record_leap_dataset_for_task(
        "MiniYOCO-LM-Muon",
        lambda: YOCOLanguageModel(256, 128, 2, 2, 4, 128, 48),
        sf_lm, pf_lm, device, num_steps=220, leap_k=8, use_muon=True, muon_lr=0.025, seed=45,
    )

    # ------------------------------------------------------------------
    # PHASE 2: 2-Stage Training (Imitation + Differentiable Meta-Loss!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("PHASE 2: 2-Stage Training of NeuralOpt-Pure, NeuralOpt-Muon & Meta-Leap", flush=True)
    print("=" * 78, flush=True)

    task_specs = [
        {
            "name": "FMNIST-CNN",
            "model_fn": lambda: CompactCNN(),
            "step_batch_fn": sf_c,
            "val_loss_fn": make_functional_cls_val_fn(fmnist, batch_size=128, seed=1),
            "supports_meta": True,
        },
        {
            "name": "FMNIST-AE",
            "model_fn": lambda: ConvAutoencoder(),
            "step_batch_fn": sf_ae,
            "val_loss_fn": make_functional_ae_val_fn(fmnist, batch_size=128, seed=2),
            "supports_meta": True,
        },
        {
            "name": "MiniYOCO-LM",
            "model_fn": lambda: YOCOLanguageModel(256, 128, 2, 2, 4, 128, 48),
            "step_batch_fn": sf_lm,
            "val_loss_fn": None,
            "supports_meta": False,
        },
    ]

    ed_pure, info_pure = train_neural_optimizer_2stage(
        "NeuralOpt-Pure", use_muon_feature=False, task_specs=task_specs,
        device=device, stage_a_iters=120, stage_b_meta_iters=36, unroll_steps=3, seed=42,
    )
    ed_muon, info_muon = train_neural_optimizer_2stage(
        "NeuralOpt-Muon", use_muon_feature=True, task_specs=task_specs,
        device=device, stage_a_iters=120, stage_b_meta_iters=36, unroll_steps=3, seed=43,
    )

    # Meta-Leap+Verify: Stage A (imitation) -> Stage B (direct post-leap val_loss!)
    leap_ed, _ = train_leap_editor("MetaLeap-StageA", [ds_cnn, ds_ae, ds_yoco], device, iters=1800, batch_size=8192, lr=3e-3, seed=7)
    print("\n[Meta-Leap StageB] Fine-tuning directly on post-leap val_loss via functional_call...", flush=True)
    leap_meta_info = finetune_leap_with_meta_loss(
        leap_ed, lambda: CompactCNN(), sf_c, make_functional_cls_val_fn(fmnist, batch_size=128, seed=5),
        device, lambda m: build_muon_optimizer(m, muon_lr=0.02, adam_lr=3e-3),
        outer_iters=60, warmup_steps=12, meta_lr=1e-3, lambda_imit=0.05, leap_k=8, seed=123,
    )
    print(
        f"  [Meta-Leap StageB] avg Δval_loss first10={leap_meta_info['mean_delta_loss_first10']:+.4f} "
        f"-> last10={leap_meta_info['mean_delta_loss_last10']:+.4f}",
        flush=True,
    )

    # Save compact versionable checkpoints (~100-115 KB each!)
    torch.save(ed_pure.state_dict(), os.path.join(args.ckpt_dir, "neural_opt_pure.pt"))
    torch.save(ed_muon.state_dict(), os.path.join(args.ckpt_dir, "neural_opt_muon.pt"))
    torch.save(leap_ed.state_dict(), os.path.join(args.ckpt_dir, "meta_leap_editor.pt"))

    # ------------------------------------------------------------------
    # PHASE 3: Zero-Shot Multi-Seed Benchmarks (4 Targets, 3 Seeds!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("PHASE 3: Zero-Shot Multi-Seed Benchmarks (3 Seeds, Frozen ~25k Editors)", flush=True)
    print("=" * 78, flush=True)

    @torch.no_grad()
    def fast_fmnist_probe(m):
        m.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            return float(F.cross_entropy(m(fmnist["probe_X"][:64]).float(), fmnist["probe_y"][:64]).item())

    @torch.no_grad()
    def fast_cifar_probe(m):
        m.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            return float(F.cross_entropy(m(cifar["probe_X"][:64]).float(), cifar["probe_y"][:64]).item())

    pr_t = shks["probe"]
    s_len = 192
    stride = max(1, (len(pr_t) - s_len - 1) // 8)
    px = torch.stack([pr_t[i * stride:i * stride + s_len] for i in range(8)])
    py = torch.stack([pr_t[i * stride + 1:i * stride + 1 + s_len] for i in range(8)])

    @torch.no_grad()
    def fast_lm_probe(m):
        m.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = m(px)
            return float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), py.reshape(-1)).item())

    b_cfgs = [
        {
            "name": "WideCNN 1.5M (FashionMNIST 7x)",
            "model_fn": lambda: WideCNN(),
            "make_fns": lambda s: make_cls_fns(fmnist, 256, device, s),
            "fast_probe": fast_fmnist_probe,
            "budget": 16.0, "max_steps": 240, "eval_every": 10, "muon_lr": 0.02, "adam_lr": 2.5e-3,
            "methods": [("AdamW", "adamw"), ("Muon+AdamW", "muon"), ("NeuralOpt-Pure", "neural_pure"), ("NeuralOpt-Muon", "neural_muon"), ("Muon + Meta-Leap", "muon_meta_leap")],
        },
        {
            "name": "ResNetTiny 4.0M (CIFAR-10 19x)",
            "model_fn": lambda: ResNetTiny(),
            "make_fns": lambda s: make_cls_fns(cifar, 256, device, s, augment_flip=True),
            "fast_probe": fast_cifar_probe,
            "budget": 26.0, "max_steps": 240, "eval_every": 8, "muon_lr": 0.025, "adam_lr": 2.5e-3,
            "methods": [("AdamW", "adamw"), ("Muon+AdamW", "muon"), ("NeuralOpt-Pure", "neural_pure"), ("NeuralOpt-Muon", "neural_muon"), ("Muon + Meta-Leap", "muon_meta_leap")],
        },
        {
            "name": "YOCO-Medium 13.5M (Shakespeare 65x)",
            "model_fn": lambda: YOCOLanguageModel(256, 384, 4, 4, 6, 192, 64),
            "make_fns": lambda s: make_lm_fns(shks, 32, 192, device, s),
            "fast_probe": fast_lm_probe,
            "budget": 26.0, "max_steps": 240, "eval_every": 10, "muon_lr": 0.02, "adam_lr": 2.5e-3,
            "methods": [("AdamW", "adamw"), ("Muon+AdamW", "muon"), ("NeuralOpt-Pure", "neural_pure"), ("NeuralOpt-Muon", "neural_muon"), ("Muon + Meta-Leap", "muon_meta_leap")],
        },
        {
            "name": "WideConvAE 1.0M (CIFAR-10 MSE)",
            "model_fn": lambda: WideConvAutoencoder(),
            "make_fns": lambda s: make_rgb_ae_fns(cifar, 128, device, s),
            "fast_probe": lambda m: 0.0,
            "budget": 18.0, "max_steps": 220, "eval_every": 10, "muon_lr": 0.02, "adam_lr": 2.5e-3,
            "methods": [("AdamW", "adamw"), ("Muon+AdamW", "muon"), ("NeuralOpt-Pure", "neural_pure"), ("NeuralOpt-Muon", "neural_muon")],
        },
    ]

    bench_agg = {}
    curvature_data = {}
    csv_rows = []

    for cfg in b_cfgs:
        print(f"\n--- {cfg['name']} (budget={cfg['budget']}s x {len(seeds)} seeds) ---", flush=True)
        bench_agg[cfg["name"]] = {}
        for lbl, meth in cfg["methods"]:
            runs = []
            for s in seeds:
                sf, _, vf = cfg["make_fns"](s)
                ne = ed_pure if meth == "neural_pure" else (ed_muon if meth == "neural_muon" else None)
                le = leap_ed if meth == "muon_meta_leap" else None
                rec_curv = (meth == "neural_muon" and s == seeds[0])
                r = run_v3_single(
                    lbl, meth, cfg["model_fn"], sf, cfg["fast_probe"], vf, device,
                    cfg["budget"], cfg["max_steps"], cfg["eval_every"], cfg["muon_lr"], cfg["adam_lr"],
                    seed=s, neural_editor=ne, leap_editor=le, record_curvature=rec_curv,
                )
                runs.append(r)
                if rec_curv and "layer_curvature" in r:
                    curvature_data[cfg["name"]] = r["layer_curvature"]

            losses = [r["best_val_loss"] for r in runs]
            ppls = [r["best_val_ppl"] for r in runs]
            accs = [r["best_val_acc"] for r in runs if r["best_val_acc"] is not None]
            steps = [r["real_steps"] for r in runs]
            acc_rates = [r["accept_rate"] for r in runs]
            entry = {
                "best_loss_mean": round(float(np.mean(losses)), 5),
                "best_loss_std": round(float(np.std(losses)), 5),
                "best_ppl_mean": round(float(np.mean(ppls)), 4),
                "best_ppl_std": round(float(np.std(ppls)), 4),
                "best_acc_mean": round(float(np.mean(accs)), 5) if accs else None,
                "best_acc_std": round(float(np.std(accs)), 5) if accs else None,
                "steps_mean": round(float(np.mean(steps)), 1),
                "accept_rate_mean": round(float(np.mean(acc_rates)), 4),
                "runs": runs,
            }
            bench_agg[cfg["name"]][lbl] = entry
            acc_s = f" | acc={entry['best_acc_mean']*100:.2f}±{entry['best_acc_std']*100:.2f}%" if entry["best_acc_mean"] is not None else ""
            leap_s = f" | leap_acc={entry['accept_rate_mean']*100:.1f}%" if meth == "muon_meta_leap" else ""
            print(
                f"  [{lbl:18s}] loss={entry['best_loss_mean']:.4f}±{entry['best_loss_std']:.4f} | "
                f"ppl={entry['best_ppl_mean']:.3f} | steps={entry['steps_mean']:5.1f}{acc_s}{leap_s}",
                flush=True,
            )
            csv_rows.append({
                "benchmark": cfg["name"],
                "method": lbl,
                "best_loss_mean": entry["best_loss_mean"],
                "best_loss_std": entry["best_loss_std"],
                "best_ppl_mean": entry["best_ppl_mean"],
                "best_acc_mean": entry["best_acc_mean"],
                "best_acc_std": entry["best_acc_std"],
                "steps_mean": entry["steps_mean"],
                "accept_rate_mean": entry["accept_rate_mean"],
            })

    # ------------------------------------------------------------------
    # PHASE 4: Scaling Curve (207k -> 35M + Power-Law Projection!)
    # ------------------------------------------------------------------
    scaling = measure_scaling_curve(device, ed_pure, ed_muon)

    # ------------------------------------------------------------------
    # Save Summary JSON, CSV, and All 6 High-Res Figures
    # ------------------------------------------------------------------
    meta_ablation = {
        "nopt_pure_learned_lr_2d": info_pure["learned_lr_2d"],
        "nopt_pure_learned_lr_1d": info_pure["learned_lr_1d"],
        "nopt_pure_meta_gains": info_pure["stage_b_val_gains"],
        "nopt_muon_learned_lr_2d": info_muon["learned_lr_2d"],
        "nopt_muon_learned_lr_1d": info_muon["learned_lr_1d"],
        "nopt_muon_meta_gains": info_muon["stage_b_val_gains"],
        "leap_meta_gains": leap_meta_info["post_leap_delta_loss_hist"],
        "leap_first10_delta": leap_meta_info["mean_delta_loss_first10"],
        "leap_last10_delta": leap_meta_info["mean_delta_loss_last10"],
    }

    summary = {
        "config": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "bf16": torch.cuda.is_bf16_supported() if device.type == "cuda" else False,
            "seeds": seeds,
            "neural_opt_pure_params": count_params(ed_pure),
            "neural_opt_muon_params": count_params(ed_muon),
            "meta_leap_params": count_params(leap_ed),
            "elapsed_sec": round(time.time() - t_all, 2),
        },
        "benchmarks": {
            bn: {
                lbl: {k: v for k, v in md.items() if k != "runs"}
                for lbl, md in bdata.items()
            }
            for bn, bdata in bench_agg.items()
        },
        "scaling": scaling,
        "meta_ablation": {
            k: v for k, v in meta_ablation.items() if not isinstance(v, list)
        },
    }

    with open(os.path.join(args.out_dir, "results_v3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out_dir, "tables_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    save_all_v3_figures(args.out_dir, bench_agg, scaling, meta_ablation, curvature_data)

    print("\n" + "=" * 78, flush=True)
    print(f"V3 SCIENTIFIC PROOF COMPLETE in {time.time() - t_all:.1f}s!", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
