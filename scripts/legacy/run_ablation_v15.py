"""
Decisive Scientific Ablation for NWL-1 / NWL-1.5 (`scripts/run_ablation_v15.py`)
================================================================================
Directly tests whether the 102K neural modulator learns anything beyond the
imitated Stage-A recipe (`NorMuon lr=0.018 + cosine decay`), using:
  1. 3 independent seeds (101, 202, 303) reported as mean +/- std.
  2. Unseen LM corpus (Alice in Wonderland, never seen during proxy training!)
     on BOTH YOCO-Medium 13.5M (150 steps) and SparseMoE-Large 14.4M (120 steps).
  3. Unseen vision dataset (CIFAR-10) on ResNetTiny 4.0M (120 steps).
  4. Tuned 3-point LR sweep for AdamW AND exact Stage-A recipe baseline:
     `NorMuon (lr=0.018 + exact Stage-A cosine: 0.12 + 0.88 * 0.5 * (1 + cos(pi * t / T)))`.
"""

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from nwl.datasets import load_cifar10, make_cls_fns, make_lm_fns
from nwl.models import ResNetTiny, YOCOLanguageModel
from nwl.models_v4 import build_sparse_moe_large
from nwl.nwl1 import FastLiveNWL1Optimizer, NWL1Editor
from nwl.spectral import build_normuon_optimizer


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_alice_corpus(data_dir: str, device: torch.device) -> dict:
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "alice_unseen.txt")
    if not os.path.exists(path):
        urls = [
            "https://www.gutenberg.org/files/11/11-0.txt",
            "https://raw.githubusercontent.com/mmcky/nyu-econ-370/master/themes/data/alice.txt",
        ]
        for u in urls:
            try:
                urllib.request.urlretrieve(u, path)
                if os.path.getsize(path) > 50_000:
                    break
            except Exception:
                continue
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    raw = torch.tensor(list(text.encode("utf-8", errors="ignore")), dtype=torch.long)
    n = raw.numel()
    n_tr = int(n * 0.80)
    n_pr = int(n * 0.90)
    return {
        "vocab_size": 256,
        "train": raw[:n_tr].to(device),
        "probe": raw[n_tr:n_pr].to(device),
        "val": raw[n_pr:].to(device),
        "n_bytes": n,
    }


def stage_a_cosine_mult(step: int, total_steps: int) -> float:
    prog = min(float(step) / float(max(total_steps, 1)), 1.0)
    return 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))


def eval_one(
    make_model,
    make_fns,
    method: str,
    editor: NWL1Editor,
    device: torch.device,
    num_steps: int,
    seed: int,
    lr: float = 1e-3,
    use_stage_a_cos: bool = False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = make_model().to(device)
    sfn, _, vfn = make_fns(seed)
    has_native_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    use_amp = (device.type == "cuda")

    opt = None
    live = None
    base_lrs = []
    if method == "adamw":
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        base_lrs = [lr]
    elif method == "normuon":
        adam_lr = 0.0025 if use_stage_a_cos else (lr * 0.15)
        opt = build_normuon_optimizer(model, muon_lr=lr, adam_lr=adam_lr, wd=1e-4, ns_steps=5)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "nwl1":
        live = FastLiveNWL1Optimizer(
            model, editor, device, lr_mult=1.0, total_steps=num_steps,
            use_compile=False, use_triton=True, use_batched_normuon=True, quant_states=True,
        )
    else:
        raise ValueError(method)

    sync()
    t0 = time.perf_counter()
    for step in range(1, num_steps + 1):
        if opt is not None and use_stage_a_cos:
            mult = stage_a_cosine_mult(step, num_steps)
            for g, blr in zip(opt.param_groups, base_lrs):
                if g.get("use_muon", False):
                    g["muon_lr"] = blr * mult
                elif "adam_lr" in g:
                    g["adam_lr"] = blr * mult
                else:
                    g["lr"] = blr * mult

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
            live.step(loss_val, use_amp=True)
    sync()
    wall = time.perf_counter() - t0
    final_v = vfn(model)
    del model, opt, live
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {**final_v, "wall_sec": round(wall, 2), "ms_per_step": round(1000.0 * wall / num_steps, 2)}


def summarize(runs):
    losses = [r["loss"] for r in runs]
    ms = [r["ms_per_step"] for r in runs]
    out = {
        "loss_mean": round(float(np.mean(losses)), 4),
        "loss_std": round(float(np.std(losses)), 4),
        "ms_mean": round(float(np.mean(ms)), 2),
        "runs": runs,
    }
    if runs[0].get("ppl") is not None:
        ppls = [r["ppl"] for r in runs]
        out["ppl_mean"] = round(float(np.mean(ppls)), 2)
        out["ppl_std"] = round(float(np.std(ppls)), 2)
    if runs[0].get("acc") is not None:
        accs = [r["acc"] for r in runs]
        out["acc_mean"] = round(float(np.mean(accs)), 4)
        out["acc_std"] = round(float(np.std(accs)), 4)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/nwl1-110k.safetensors")
    parser.add_argument("--tag", type=str, default="nwl1_v10")
    parser.add_argument("--out", type=str, default="results/nwl15/ablation_v10.json")
    parser.add_argument("--data-dir", type=str, default=os.environ.get("NWL_DATA_DIR", "data"))
    parser.add_argument("--seeds", type=str, default="101,202,303")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"=== Decisive Ablation ({args.tag}) | {device} | ckpt={args.ckpt} | seeds={seeds} ===", flush=True)

    editor = NWL1Editor().to(device)
    editor.load_state_dict(load_file(args.ckpt, device=str(device)), strict=False)
    editor.eval()

    alice = load_alice_corpus(args.data_dir, device)
    cifar = load_cifar10(args.data_dir, device)
    print(f"Loaded Alice unseen corpus ({alice['n_bytes']:,} bytes) + CIFAR-10", flush=True)

    tasks = [
        (
            "YOCO-Medium-13.5M (Alice Unseen, 150st)",
            lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6),
            lambda s: make_lm_fns(alice, 16, 128, device, s),
            150,
            [
                ("AdamW_lr3e-4", "adamw", 3e-4, False),
                ("AdamW_lr1e-3", "adamw", 1e-3, False),
                ("AdamW_lr3e-3", "adamw", 3e-3, False),
                ("NorMuon_fixed_0.015", "normuon", 0.015, False),
                ("NorMuon_StageA_Cos_0.018", "normuon", 0.018, True),
                (f"NWL1_{args.tag}", "nwl1", 1.0, False),
            ],
        ),
        (
            "SparseMoE-Large-14.4M (Alice Unseen, 120st)",
            lambda: build_sparse_moe_large(vocab_size=256),
            lambda s: make_lm_fns(alice, 16, 64, device, s),
            120,
            [
                ("AdamW_lr3e-4", "adamw", 3e-4, False),
                ("AdamW_lr1e-3", "adamw", 1e-3, False),
                ("AdamW_lr3e-3", "adamw", 3e-3, False),
                ("NorMuon_fixed_0.015", "normuon", 0.015, False),
                ("NorMuon_StageA_Cos_0.018", "normuon", 0.018, True),
                (f"NWL1_{args.tag}", "nwl1", 1.0, False),
            ],
        ),
        (
            "ResNetTiny-4.0M (CIFAR-10, 120st)",
            lambda: ResNetTiny(num_classes=10),
            lambda s: make_cls_fns(cifar, 64, device, s),
            120,
            [
                ("AdamW_lr5e-4", "adamw", 5e-4, False),
                ("AdamW_lr1.5e-3", "adamw", 1.5e-3, False),
                ("AdamW_lr3e-3", "adamw", 3e-3, False),
                ("NorMuon_fixed_0.015", "normuon", 0.015, False),
                ("NorMuon_StageA_Cos_0.018", "normuon", 0.018, True),
                (f"NWL1_{args.tag}", "nwl1", 1.0, False),
            ],
        ),
    ]

    results = {"tag": args.tag, "ckpt": args.ckpt, "seeds": seeds, "tasks": {}}
    for tname, make_m, make_f, n_steps, methods in tasks:
        print(f"\n--- {tname} ---", flush=True)
        results["tasks"][tname] = {}
        for mlabel, mtype, lr, use_cos in methods:
            runs = [eval_one(make_m, make_f, mtype, editor, device, n_steps, sd, lr=lr, use_stage_a_cos=use_cos) for sd in seeds]
            sm = summarize(runs)
            results["tasks"][tname][mlabel] = sm
            extra = f"ppl={sm['ppl_mean']:.2f}±{sm['ppl_std']:.2f}" if "ppl_mean" in sm else f"acc={100*sm['acc_mean']:.2f}±{100*sm['acc_std']:.2f}%"
            print(f"  {mlabel:<26} | loss={sm['loss_mean']:.4f}±{sm['loss_std']:.4f} | {extra:<18} | {sm['ms_mean']:6.1f} ms/st", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Saved {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
