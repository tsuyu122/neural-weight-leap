"""
v2.1 Calibrated Leap+Verify Wall-Clock Experiment
=================================================
Reuses the ALREADY-TRAINED zero-shot `multitask_leap_editor.pt` (25k params)
and cached datasets in /content/data to test our two diagnostic fixes from v2.0:
  1) Ultra-light Verify batch (64 vision imgs / 8 LM seqs -> <3% overhead!)
  2) Calibrated leap scale search [0.5, 0.25, 0.12] to prevent valley overshoot
  3) Tests BOTH `AdamW + NeuralLeap` AND `Muon + NeuralLeap` vs `LinearLeap`
     on WideCNN (1.5M), ResNetTiny CIFAR-10 (4.0M), and YOCO-Medium (13.5M)!
"""

import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from legacy.editor import GlobalLossTracker, HierarchicalLeapEditor, M_HIST, OnlineTrajectoryState
from nwl.models import ResNetTiny, WideCNN, YOCOLanguageModel
from legacy.muon import MuonAdamW, build_muon_optimizer
from legacy.leap_runner import cuda_sync, time_to_target
from nwl.datasets import load_cifar10, load_fashion_mnist, load_tiny_shakespeare, make_cls_fns, make_lm_fns


def run_calibrated_bench(
    label: str,
    base_opt: str,        # "adamw" or "muon"
    leap_mode: str,       # "none", "linear", "neural"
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
    leap_every_m: int = 8,
    leap_k: int = 8,
    editor: HierarchicalLeapEditor = None,
    seed: int = 999,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_fn().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if base_opt == "adamw":
        opt = torch.optim.AdamW(params, lr=adam_lr, weight_decay=1e-4)
    else:
        opt = build_muon_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    traj_state = OnlineTrajectoryState(model, device) if leap_mode == "neural" else None
    loss_tracker = GlobalLossTracker(leap_k=leap_k) if leap_mode != "none" else None
    if editor is not None:
        editor.eval()

    anchor_weights = None
    init_val = eval_val_fn(model)
    curve = [{
        "wall_sec": 0.0,
        "real_steps": 0,
        "leaps_accepted": 0,
        "val_loss": init_val["loss"],
        "val_ppl": init_val.get("ppl", math.exp(min(init_val["loss"], 20.0))),
        "val_acc": init_val.get("acc", None),
    }]

    wall_sec = 0.0
    leap_time_sec = 0.0
    real_steps = 0
    leaps_attempted = 0
    leaps_accepted = 0
    accepted_scales = []
    # Calibrated initial multiplier (Muon takes larger steps -> start gentler at 0.35; AdamW -> 0.75)
    scale_mult = 0.35 if base_opt == "muon" else 0.75

    _ = fast_probe_fn(model)
    cuda_sync(device)

    while real_steps < max_real_steps and wall_sec < time_budget_sec:
        cuda_sync(device)
        t_s = time.perf_counter()

        if leap_mode == "neural":
            prev_params = [p.detach().reshape(-1).float().clone() for p in params]
        if leap_mode == "linear" and (real_steps % leap_every_m == 0):
            anchor_weights = [p.detach().clone() for p in params]

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = step_batch_fn(model, real_steps)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if leap_mode == "neural":
            g_dw_norm, g_w_norm = traj_state.update(params, prev_params)

        cuda_sync(device)
        wall_sec += (time.perf_counter() - t_s)
        real_steps += 1

        if leap_mode != "none" and real_steps >= max(M_HIST, leap_every_m) and (real_steps % leap_every_m == 0):
            cuda_sync(device)
            t_l = time.perf_counter()
            leaps_attempted += 1

            pre_loss = fast_probe_fn(model)
            if leap_mode == "neural":
                g_feat = loss_tracker.update_and_get_features(pre_loss, g_dw_norm, g_w_norm, device)
                leaps = traj_state.predict_leap(editor, model, g_feat, use_amp=use_amp)
            else:
                ratio = leap_k / float(leap_every_m)
                leaps = [(p.detach() - aw) * ratio for p, aw in zip(params, anchor_weights)]

            saved_w = [p.detach().clone() for p in params]
            accepted = False
            best_alpha = 0.0
            with torch.no_grad():
                for mult in (1.0, 0.4):
                    alpha = mult * scale_mult
                    for p, sw, lp in zip(params, saved_w, leaps):
                        p.copy_(sw + alpha * lp)
                    cand_loss = fast_probe_fn(model)
                    if math.isfinite(cand_loss) and cand_loss < pre_loss - 1e-4:
                        best_alpha = alpha
                        accepted = True
                        break
                if not accepted:
                    for p, sw in zip(params, saved_w):
                        p.copy_(sw)
                    scale_mult = max(scale_mult * 0.75, 0.05)
                else:
                    leaps_accepted += 1
                    accepted_scales.append(best_alpha)
                    scale_mult = min(scale_mult * 1.15, 1.5)
                    if isinstance(opt, MuonAdamW):
                        opt.damp_momentum(0.90)

            loss_tracker.record_leap_outcome(accepted)
            cuda_sync(device)
            dt_leap = time.perf_counter() - t_l
            leap_time_sec += dt_leap
            wall_sec += dt_leap

        if real_steps % eval_every_steps == 0 or real_steps == max_real_steps or wall_sec >= time_budget_sec:
            v = eval_val_fn(model)
            curve.append({
                "wall_sec": round(wall_sec, 4),
                "real_steps": real_steps,
                "leaps_accepted": leaps_accepted,
                "val_loss": v["loss"],
                "val_ppl": v.get("ppl", math.exp(min(v["loss"], 20.0))),
                "val_acc": v.get("acc", None),
            })

    best_pt = min(curve, key=lambda c: c["val_loss"])
    acc_rate = (leaps_accepted / leaps_attempted) if leaps_attempted > 0 else 0.0
    summary = {
        "label": label,
        "wall_sec": round(wall_sec, 3),
        "leap_overhead_sec": round(leap_time_sec, 3),
        "leap_overhead_pct": round(100.0 * leap_time_sec / max(wall_sec, 1e-6), 2),
        "real_steps": real_steps,
        "leaps_attempted": leaps_attempted,
        "leaps_accepted": leaps_accepted,
        "accept_rate": round(acc_rate, 4),
        "mean_accepted_scale": round(float(np.mean(accepted_scales)), 3) if accepted_scales else 0.0,
        "best_val_loss": best_pt["val_loss"],
        "best_val_ppl": best_pt["val_ppl"],
        "best_val_acc": max((c["val_acc"] for c in curve if c["val_acc"] is not None), default=None),
        "time_to_best_sec": best_pt["wall_sec"],
    }
    acc_str = f" | best_acc={summary['best_val_acc']*100:.2f}%" if summary["best_val_acc"] is not None else ""
    print(
        f"  [{label:26s}] {wall_sec:5.2f}s (leap={leap_time_sec:4.2f}s,{summary['leap_overhead_pct']:4.1f}%) | "
        f"steps={real_steps:3d} | leaps={leaps_accepted:2d}/{leaps_attempted:2d} ({acc_rate*100:3.0f}%, α={summary['mean_accepted_scale']:.2f}) | "
        f"best_loss={best_pt['val_loss']:.4f} ppl={best_pt['val_ppl']:.3f}{acc_str}",
        flush=True,
    )
    return {"summary": summary, "curve": curve}


def main():
    out_dir = "/content/results_v2_1"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    print("=" * 76, flush=True)
    print("v2.1 CALIBRATED LEAP+VERIFY BENCHMARK (Fast 64-img/8-seq Probe + Adaptive α)", flush=True)
    print("=" * 76, flush=True)

    fmnist = load_fashion_mnist("/content/data", device)
    cifar = load_cifar10("/content/data", device)
    shks = load_tiny_shakespeare("/content/data", device)

    # Load frozen zero-shot MultiTask-LeapEditor (25,075 params!)
    editor = HierarchicalLeapEditor(hidden_ctrl=128, hidden_micro=16).to(device)
    editor.load_state_dict(torch.load("/content/results_v2/multitask_leap_editor.pt", map_location=device))
    editor.eval()

    # Fast 64-image / 8-seq probes (<5 ms!)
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

    # Fast 8-seq Shakespeare probe
    pr_t = shks["probe"]
    seq_len = 192
    stride = max(1, (len(pr_t) - seq_len - 1) // 8)
    px = torch.stack([pr_t[i * stride:i * stride + seq_len] for i in range(8)])
    py = torch.stack([pr_t[i * stride + 1:i * stride + 1 + seq_len] for i in range(8)])

    @torch.no_grad()
    def fast_lm_probe(m):
        m.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = m(px)
            return float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), py.reshape(-1)).item())

    configs = [
        {
            "name": "WideCNN 1.5M (FashionMNIST)",
            "model_fn": lambda: WideCNN(),
            "make_fns": lambda: make_cls_fns(fmnist, 256, device, 999),
            "fast_probe": fast_fmnist_probe,
            "budget": 18.0, "max_steps": 240, "eval_every": 10, "muon_lr": 0.02, "adam_lr": 2.5e-3,
        },
        {
            "name": "ResNetTiny 4.0M (CIFAR-10 UNSEEN)",
            "model_fn": lambda: ResNetTiny(),
            "make_fns": lambda: make_cls_fns(cifar, 256, device, 999, augment_flip=True),
            "fast_probe": fast_cifar_probe,
            "budget": 35.0, "max_steps": 240, "eval_every": 8, "muon_lr": 0.025, "adam_lr": 2.5e-3,
        },
        {
            "name": "YOCO-Medium 13.5M (Shakespeare)",
            "model_fn": lambda: YOCOLanguageModel(256, 384, 4, 4, 6, 192, 64),
            "make_fns": lambda: make_lm_fns(shks, 32, 192, device, 999),
            "fast_probe": fast_lm_probe,
            "budget": 40.0, "max_steps": 240, "eval_every": 10, "muon_lr": 0.02, "adam_lr": 2.5e-3,
        },
    ]

    all_out = {}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    colors = {
        "AdamW": "#666666",
        "AdamW + NeuralLeap": "#2a9d8f",
        "Muon+AdamW": "#1d3557",
        "Muon + LinearLeap": "#f4a261",
        "Muon + NeuralLeap": "#e63946",
    }

    for col, cfg in enumerate(configs):
        print(f"\n--- {cfg['name']} (budget={cfg['budget']}s) ---", flush=True)
        runs = []
        for label, b_opt, l_mode, ed in [
            ("AdamW", "adamw", "none", None),
            ("AdamW + NeuralLeap", "adamw", "neural", editor),
            ("Muon+AdamW", "muon", "none", None),
            ("Muon + LinearLeap", "muon", "linear", None),
            ("Muon + NeuralLeap", "muon", "neural", editor),
        ]:
            sf, _, vf = cfg["make_fns"]()
            r = run_calibrated_bench(
                label, b_opt, l_mode, cfg["model_fn"], sf, cfg["fast_probe"], vf, device,
                cfg["budget"], cfg["max_steps"], cfg["eval_every"], cfg["muon_lr"], cfg["adam_lr"],
                leap_every_m=8, leap_k=8, editor=ed, seed=999,
            )
            runs.append(r)

        # Target losses: one for AdamW comparison, one for Muon comparison
        t_adam = round(runs[0]["summary"]["best_val_loss"] + 0.03, 4)
        t_muon = round(runs[2]["summary"]["best_val_loss"] + 0.03, 4)
        ttt_adam = {r["summary"]["label"]: time_to_target(r["curve"], t_adam) for r in runs[:2]}
        ttt_muon = {r["summary"]["label"]: time_to_target(r["curve"], t_muon) for r in runs[2:]}
        print(f"  >> Time-to-Target (AdamW <= {t_adam}): {ttt_adam}", flush=True)
        print(f"  >> Time-to-Target (Muon  <= {t_muon}): {ttt_muon}", flush=True)

        all_out[cfg["name"]] = {
            "target_adam": t_adam, "ttt_adam": ttt_adam,
            "target_muon": t_muon, "ttt_muon": ttt_muon,
            "summaries": [r["summary"] for r in runs],
        }

        ax = axes[col]
        for r in runs:
            lbl = r["summary"]["label"]
            ls = "--" if "Leap" not in lbl else "-"
            lw = 2.3 if "NeuralLeap" in lbl else 1.8
            ax.plot([p["wall_sec"] for p in r["curve"]], [p["val_loss"] for p in r["curve"]],
                    color=colors[lbl], ls=ls, lw=lw, label=lbl)
        ax.set_title(f"{cfg['name']}\n(Calibrated Wall-Clock Seconds)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Wall-Clock Time (s)")
        ax.set_ylabel("Validation Loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_v2_1_calibrated_wallclock.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(out_dir, "results_v2_1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print("\nV2.1 CALIBRATED DONE!", flush=True)


if __name__ == "__main__":
    main()
