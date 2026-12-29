"""
Multi-Task Leap Dataset Recorder, Editor Trainer, and Exact Wall-Clock Leap+Verify Runner.
"""

import math
import random
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from legacy.editor import (
    GlobalLossTracker,
    HierarchicalLeapEditor,
    M_HIST,
    N_GLOBAL_F,
    N_PARAM_F,
    N_TENSOR_F,
    OnlineTrajectoryState,
)
from legacy.muon import MuonAdamW, build_muon_optimizer


def cuda_sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ==============================================================================
# Phase 1: Record Multi-Step Leap Training Samples from Any Task
# ==============================================================================

def record_leap_dataset_for_task(
    task_name: str,
    model_fn: Callable[[], nn.Module],
    step_batch_fn: Callable[[nn.Module, int], torch.Tensor],
    eval_probe_fn: Callable[[nn.Module], float],
    device: torch.device,
    num_steps: int = 320,
    leap_k: int = 8,
    samples_per_tensor_per_step: int = 128,
    use_muon: bool = True,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-3,
    seed: int = 42,
    sample_every: int = 2,
) -> dict:
    """
    Trains `model` for `num_steps` and extracts compact multi-step leap training pairs:
      (global_feat_t, tensor_feat_t, param_feat_t)  --->  (W_{t+leap_k} - W_t) / dw_rms_t
    Stores only sampled parameter rows (super compact in RAM/VRAM!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_fn().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if use_muon:
        opt = build_muon_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr)
    else:
        opt = torch.optim.AdamW(params, lr=adam_lr, weight_decay=1e-4)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    traj_state = OnlineTrajectoryState(model, device)
    loss_tracker = GlobalLossTracker(leap_k=leap_k)

    # Ring buffer of pending snapshots waiting `leap_k` steps to get their ground-truth leap target!
    pending: Dict[int, dict] = {}
    g_list, t_list, p_list, y_list = [], [], [], []
    loss_curve = []
    t0 = time.time()

    for step in range(num_steps):
        # 1) Save snapshot BEFORE step `step` (if past minimal warmup and on sampling stride)
        if step >= M_HIST and step % sample_every == 0 and (step + leap_k) < num_steps:
            # Evaluate probe loss for global feature
            p_loss = eval_probe_fn(model)
            # Global norms
            g_w_norm = math.sqrt(sum(float((p.detach().float() ** 2).sum().item()) for p in params) + 1e-16)
            g_dw_norm = math.sqrt(sum(b["dw_rms"] ** 2 * m["numel"] for b, m in zip(traj_state.buffers, traj_state.meta)) + 1e-16)
            g_feat = loss_tracker.update_and_get_features(p_loss, g_dw_norm, g_w_norm, device)

            snap_entries = []
            for tid, p in enumerate(params):
                n = p.numel()
                k_sub = min(samples_per_tensor_per_step, n)
                idx = torch.randint(0, n, (k_sub,), device=device) if k_sub < n else torch.arange(n, device=device)
                t_feat, p_feat_all, dw_rms = traj_state.build_tensor_inputs(tid, p)
                snap_entries.append({
                    "tid": tid,
                    "idx": idx,
                    "w_start": p.detach().reshape(-1).float()[idx].clone(),
                    "t_feat": t_feat.cpu(),
                    "p_feat": p_feat_all[idx].cpu(),
                    "dw_rms": dw_rms,
                })
            pending[step + leap_k] = {
                "g_feat": g_feat.cpu(),
                "entries": snap_entries,
            }
            loss_curve.append((step, p_loss))

        # 2) Resolve any snapshot whose target step `step` has just arrived!
        if step in pending:
            snap = pending.pop(step)
            gf = snap["g_feat"]
            for ent in snap["entries"]:
                tid = ent["tid"]
                idx = ent["idx"]
                w_now = params[tid].detach().reshape(-1).float()[idx]
                true_leap = (w_now - ent["w_start"]) / ent["dw_rms"]
                k_sub = idx.numel()
                g_list.append(gf.unsqueeze(0).expand(k_sub, -1))
                t_list.append(ent["t_feat"].unsqueeze(0).expand(k_sub, -1))
                p_list.append(ent["p_feat"])
                y_list.append(true_leap.cpu())

        # 3) Standard optimizer step
        prev_params = [p.detach().reshape(-1).float().clone() for p in params]
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = step_batch_fn(model, step)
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

        traj_state.update(params, prev_params)

    final_loss = eval_probe_fn(model)
    dataset = {
        "task": task_name,
        "g": torch.cat(g_list, dim=0),
        "t": torch.cat(t_list, dim=0),
        "p": torch.cat(p_list, dim=0),
        "y": torch.cat(y_list, dim=0),
        "start_loss": loss_curve[0][1] if loss_curve else final_loss,
        "final_loss": final_loss,
    }
    print(
        f"  [Record {task_name:20s}] opt={'Muon' if use_muon else 'AdamW'} | "
        f"samples={dataset['y'].numel():,} | loss {dataset['start_loss']:.4f} -> {final_loss:.4f} | "
        f"time={time.time()-t0:.1f}s",
        flush=True,
    )
    return dataset


# ==============================================================================
# Phase 2: Train HierarchicalLeapEditor on Multi-Task Leap Datasets
# ==============================================================================

def train_leap_editor(
    name: str,
    datasets: List[dict],
    device: torch.device,
    iters: int = 2500,
    batch_size: int = 8192,
    lr: float = 3e-3,
    seed: int = 7,
    log_every: int = 500,
) -> Tuple[HierarchicalLeapEditor, List[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Keep each task balanced in sampling!
    task_tensors = []
    for ds in datasets:
        task_tensors.append({
            "g": ds["g"].to(device),
            "t": ds["t"].to(device),
            "p": ds["p"].to(device),
            "y": ds["y"].to(device),
            "n": ds["y"].numel(),
        })

    editor = HierarchicalLeapEditor(hidden_ctrl=128, hidden_micro=16).to(device)
    n_params = sum(p.numel() for p in editor.parameters())
    opt = torch.optim.AdamW(editor.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)

    n_tasks = len(task_tensors)
    per_task = batch_size // n_tasks
    loss_hist = []

    print(
        f"\n[Train {name}] editor_params={n_params:,} | tasks={[d['task'] for d in datasets]} | iters={iters}",
        flush=True,
    )
    t0 = time.time()
    editor.train()

    for it in range(iters):
        gs, ts, ps, ys = [], [], [], []
        for tt in task_tensors:
            idx = torch.randint(0, tt["n"], (per_task,), device=device)
            gs.append(tt["g"][idx])
            ts.append(tt["t"][idx])
            ps.append(tt["p"][idx])
            ys.append(tt["y"][idx])
        g_b = torch.cat(gs, dim=0)
        t_b = torch.cat(ts, dim=0)
        p_b = torch.cat(ps, dim=0)
        y_b = torch.cat(ys, dim=0)

        # Predict in asinh-compressed space for numerical stability across large leaps!
        pred = editor.forward_batch(g_b, t_b, p_b)
        l_mag = F.smooth_l1_loss(torch.asinh(pred), torch.asinh(y_b), beta=0.5)
        cos = F.cosine_similarity(pred.unsqueeze(0), y_b.unsqueeze(0), dim=1, eps=1e-6).mean()
        loss = l_mag + 0.15 * (1.0 - cos)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(editor.parameters(), 1.0)
        opt.step()
        sched.step()

        lv = float(loss.item())
        loss_hist.append(lv)
        if log_every and ((it + 1) % log_every == 0 or it == 0):
            print(
                f"  [{name}] iter {it+1:4d}/{iters} ({time.time()-t0:.1f}s) | "
                f"loss={lv:.4f} (mag={l_mag.item():.4f}, cos={cos.item():.4f})",
                flush=True,
            )

    print(f"  [{name}] DONE in {time.time()-t0:.1f}s | final_loss={loss_hist[-1]:.4f}", flush=True)
    return editor, loss_hist


# ==============================================================================
# Phase 3 & 4: Exact Wall-Clock Benchmark Engine (AdamW vs Muon vs LinearLeap vs NeuralLeap)
# ==============================================================================

def run_wallclock_benchmark(
    label: str,
    mode: str,                 # "adamw", "muon", "muon_linear_leap", "muon_neural_leap"
    model_fn: Callable[[], nn.Module],
    step_batch_fn: Callable[[nn.Module, int], torch.Tensor],
    eval_probe_fn: Callable[[nn.Module], float],
    eval_val_fn: Callable[[nn.Module], dict],
    device: torch.device,
    time_budget_sec: float = 35.0,
    max_real_steps: int = 400,
    eval_every_steps: int = 10,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-3,
    leap_every_m: int = 6,
    leap_k: int = 8,
    editor: Optional[HierarchicalLeapEditor] = None,
    seed: int = 999,
) -> dict:
    """
    Runs a strictly timed wall-clock training benchmark with `torch.cuda.synchronize()`.
    Measures ONLY training time (real steps + leap prediction + verify forward pass);
    full validation logging time is excluded from the wall-clock stopwatch!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_fn().to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    if mode == "adamw":
        opt = torch.optim.AdamW(params, lr=adam_lr, weight_decay=1e-4)
    else:
        opt = build_muon_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    use_leap = mode in ("muon_linear_leap", "muon_neural_leap")
    traj_state = OnlineTrajectoryState(model, device) if mode == "muon_neural_leap" else None
    loss_tracker = GlobalLossTracker(leap_k=leap_k) if use_leap else None
    if editor is not None:
        editor.eval()

    # For linear leap baseline: snapshot weights M steps ago
    anchor_weights: Optional[List[torch.Tensor]] = None

    # Initial eval (t=0, before starting wall-clock timer)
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
    # Adaptive scale multiplier for Leap+Verify
    scale_mult = 1.0

    # Warmup CUDA kernels (1 dummy eval outside timer)
    _ = eval_probe_fn(model)
    cuda_sync(device)

    while real_steps < max_real_steps and wall_sec < time_budget_sec:
        # ---- 1) Timed real optimizer step ----
        cuda_sync(device)
        t_s = time.perf_counter()

        if mode == "muon_neural_leap":
            prev_params = [p.detach().reshape(-1).float().clone() for p in params]
        if mode == "muon_linear_leap" and (real_steps % leap_every_m == 0):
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

        if mode == "muon_neural_leap":
            g_dw_norm, g_w_norm = traj_state.update(params, prev_params)

        cuda_sync(device)
        wall_sec += (time.perf_counter() - t_s)
        real_steps += 1

        # ---- 2) Timed Leap+Verify (every `leap_every_m` real steps) ----
        if use_leap and real_steps >= max(M_HIST, leap_every_m) and (real_steps % leap_every_m == 0):
            cuda_sync(device)
            t_l = time.perf_counter()
            leaps_attempted += 1

            # Baseline probe loss before leap (1 cheap forward pass, ZERO backprop!)
            pre_loss = eval_probe_fn(model)

            if mode == "muon_neural_leap":
                g_feat = loss_tracker.update_and_get_features(pre_loss, g_dw_norm, g_w_norm, device)
                leaps = traj_state.predict_leap(editor, model, g_feat, use_amp=use_amp)
            else:
                # Analytic Linear Extrapolation: (W_t - W_{t-M}) * (K / M)
                ratio = leap_k / float(leap_every_m)
                leaps = [(p.detach() - aw) * ratio for p, aw in zip(params, anchor_weights)]

            # Save current weights to allow clean rollback/damping
            saved_w = [p.detach().clone() for p in params]
            accepted = False
            best_alpha = 0.0
            best_cand_loss = pre_loss

            # Fast 2-point Verify: try full leap (1.0 * scale_mult), then half (0.5 * scale_mult)
            with torch.no_grad():
                for mult in (1.0, 0.5):
                    alpha = mult * scale_mult
                    for p, sw, lp in zip(params, saved_w, leaps):
                        p.copy_(sw + alpha * lp)
                    cand_loss = eval_probe_fn(model)
                    if math.isfinite(cand_loss) and cand_loss < best_cand_loss - 1e-4:
                        best_cand_loss = cand_loss
                        best_alpha = alpha
                        accepted = True
                        break

                if not accepted:
                    for p, sw in zip(params, saved_w):
                        p.copy_(sw)
                    scale_mult = max(scale_mult * 0.85, 0.25)
                else:
                    leaps_accepted += 1
                    accepted_scales.append(best_alpha)
                    scale_mult = min(scale_mult * 1.05, 1.25)
                    if isinstance(opt, MuonAdamW):
                        opt.damp_momentum(0.85)

            loss_tracker.record_leap_outcome(accepted)
            cuda_sync(device)
            dt_leap = time.perf_counter() - t_l
            leap_time_sec += dt_leap
            wall_sec += dt_leap

        # ---- 3) Periodic full validation (EXCLUDED from wall-clock timer!) ----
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
    end_pt = curve[-1]
    accept_rate = (leaps_accepted / leaps_attempted) if leaps_attempted > 0 else 0.0
    summary = {
        "label": label,
        "mode": mode,
        "wall_sec": round(wall_sec, 3),
        "leap_overhead_sec": round(leap_time_sec, 3),
        "leap_overhead_pct": round(100.0 * leap_time_sec / max(wall_sec, 1e-6), 2),
        "real_steps": real_steps,
        "leaps_attempted": leaps_attempted,
        "leaps_accepted": leaps_accepted,
        "accept_rate": round(accept_rate, 4),
        "mean_accepted_scale": round(float(np.mean(accepted_scales)), 3) if accepted_scales else 0.0,
        "start_val_loss": curve[0]["val_loss"],
        "end_val_loss": end_pt["val_loss"],
        "best_val_loss": best_pt["val_loss"],
        "best_val_ppl": best_pt["val_ppl"],
        "best_val_acc": max((c["val_acc"] for c in curve if c["val_acc"] is not None), default=None),
        "time_to_best_sec": best_pt["wall_sec"],
    }
    acc_str = f" | best_acc={summary['best_val_acc']*100:.2f}%" if summary["best_val_acc"] is not None else ""
    print(
        f"  [{label:30s}] {wall_sec:5.2f}s (leap={leap_time_sec:4.2f}s, {summary['leap_overhead_pct']:4.1f}%) | "
        f"steps={real_steps:3d} | leaps={leaps_accepted:2d}/{leaps_attempted:2d} ({accept_rate*100:4.0f}%) | "
        f"best_loss={best_pt['val_loss']:.4f} ppl={best_pt['val_ppl']:.3f}{acc_str}",
        flush=True,
    )
    return {"summary": summary, "curve": curve}


def time_to_target(curve: List[dict], target_loss: float) -> Optional[float]:
    """Interpolated wall-clock seconds to first reach `val_loss <= target_loss`."""
    for i, pt in enumerate(curve):
        if pt["val_loss"] <= target_loss:
            if i == 0:
                return 0.0
            prev = curve[i - 1]
            dv = prev["val_loss"] - pt["val_loss"]
            if dv <= 1e-12:
                return pt["wall_sec"]
            frac = (prev["val_loss"] - target_loss) / dv
            return round(prev["wall_sec"] + frac * (pt["wall_sec"] - prev["wall_sec"]), 3)
    return None
