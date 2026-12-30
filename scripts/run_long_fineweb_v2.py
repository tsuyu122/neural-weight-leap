"""
NWL-2 Phase 4: Long-Horizon Real Pretraining Validation on FineWeb-Edu
======================================================================
Trains a ~31.9M Llama (RoPE + SwiGLU + RMSNorm, GPT-2 vocab 50,257, tied head)
from scratch on real `HuggingFaceFW/fineweb-edu` (`sample-10BT`) tokens for
`3,000-5,000` steps, comparing on identical GPU, seed, and token stream:
  1. `AdamW + Warmup + CosineLR`
  2. `NorMuon (PolarExp) + Warmup + CosineLR`
  3. `NWL-2 + R6` (`total_steps = num_steps`)
  4. `NWL-2 + R6` (`total_steps = None` — adaptive decay test!)
"""

import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

from nwl.data_v2 import load_fineweb_edu_tokens
from nwl.models_v2 import build_llama_35m
from nwl.nwl2 import NWL2, load_nwl2_checkpoint
from nwl.spectral import build_normuon_optimizer
from nwl25_common import build_normuon_ema


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def warmup_cosine_mult(step: int, total_steps: int, warmup_steps: int = 100, min_ratio: float = 0.1) -> float:
    if step <= warmup_steps:
        return max(1e-2, float(step) / float(max(warmup_steps, 1)))
    prog = min(float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def run_one(method: str, fw_ds: dict, ckpt_path: str, device: torch.device,
            num_steps: int, batch_size: int, seq_len: int, grad_accum: int,
            seed: int, eval_every: int, adam_lr: float = 1e-3, muon_lr: float = 0.018):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = build_llama_35m(vocab_size=fw_ds["vocab_size"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    has_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    use_amp = (device.type == "cuda")
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tr = fw_ds["train"]
    va = fw_ds["val"]
    rng = torch.Generator(device=device).manual_seed(seed + 777)

    # Fixed validation set (16 sequences x batch_size=4 = 64 seqs)
    v_stride = max(1, (va.numel() - seq_len - 1) // 64)
    v_starts = [i * v_stride for i in range(64)]
    val_x = torch.stack([va[s:s + seq_len] for s in v_starts])
    val_y = torch.stack([va[s + 1:s + 1 + seq_len] for s in v_starts])

    @torch.no_grad()
    def eval_val():
        model.eval()
        tot_l, n_b = 0.0, 0
        for i in range(0, val_x.size(0), 8):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(val_x[i:i + 8])
            tot_l += float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), val_y[i:i + 8].reshape(-1)).item())
            n_b += 1
        lv = tot_l / max(n_b, 1)
        return round(lv, 4), round(math.exp(min(lv, 20.0)), 2)

    base_lrs = []
    if method == "adamw_cos":
        opt = torch.optim.AdamW(model.parameters(), lr=adam_lr, betas=(0.9, 0.95), weight_decay=0.05)
        base_lrs = [adam_lr]
    elif method == "adamw_cos_25e4":
        opt = torch.optim.AdamW(model.parameters(), lr=0.0025, betas=(0.9, 0.95), weight_decay=1e-4)
        base_lrs = [0.0025]
    elif method == "normuon_cos":
        opt = build_normuon_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr * 1.5, wd=0.05, ns_steps=5)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "normuon_cos_022":
        opt = build_normuon_optimizer(model, muon_lr=0.022, adam_lr=adam_lr * 1.5, wd=0.05, ns_steps=5)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "normuon_cos_matched":
        # Exact peak LR & WD matched to the NWL-2 checkpoint (muon=0.022, adam=0.0025, wd=1e-4) for 100% fair ablation!
        opt = build_normuon_optimizer(model, muon_lr=0.022, adam_lr=0.0025, wd=1e-4, ns_steps=5)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "normuon_cos_18_25":
        opt = build_normuon_optimizer(model, muon_lr=0.018, adam_lr=0.0025, wd=0.05, ns_steps=5)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "normuon_ema_018_25":
        opt = build_normuon_ema(model, muon_lr=0.018, adam_lr=0.0025, wd=0.05, adam_beta2=0.99)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "nwl2_horizon":
        editor = load_nwl2_checkpoint(ckpt_path, device)
        opt = NWL2(model, editor=editor, total_steps=num_steps, lr_mult=1.0, ns_steps=5)
    elif method == "nwl2_no_horizon":
        editor = load_nwl2_checkpoint(ckpt_path, device)
        opt = NWL2(model, editor=editor, total_steps=None, lr_mult=1.0, ns_steps=5)
    else:
        raise ValueError(method)

    l0, p0 = eval_val()
    curve = [{"step": 0, "wall_sec": 0.0, "val_loss": l0, "val_ppl": p0}]
    best_l = l0
    print(f"\n[{method}] params={n_params:,} | step 0: val_loss={l0:.4f} (ppl={p0:.2f})", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    offsets = torch.arange(seq_len + 1, device=device).unsqueeze(0)
    wall = 0.0
    for step in range(1, num_steps + 1):
        sync()
        t0 = time.perf_counter()
        if method in ("adamw_cos", "adamw_cos_25e4", "normuon_cos", "normuon_cos_022", "normuon_cos_matched", "normuon_cos_18_25", "normuon_ema_018_25"):
            mult = warmup_cosine_mult(step, num_steps, warmup_steps=min(100, num_steps // 10))
            for g, blr in zip(opt.param_groups, base_lrs):
                if g.get("use_muon", False):
                    g["muon_lr"] = blr * mult
                elif "adam_lr" in g:
                    g["adam_lr"] = blr * mult
                else:
                    g["lr"] = blr * mult

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, tr.numel() - seq_len - 1, (batch_size,), generator=rng, device=device)
            chunk = tr[starts.unsqueeze(1) + offsets]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(chunk[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1)) / grad_accum
            scaler.scale(loss).backward()
            loss_accum += float(loss.detach().item())

        if use_scaler:
            inv_s = 1.0 / max(scaler.get_scale(), 1.0)
            has_nonfinite = False
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(inv_s)
                    if not torch.isfinite(p.grad).all():
                        has_nonfinite = True
            if not has_nonfinite:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if method.startswith("nwl2"):
                    opt.step(loss=loss_accum)
                else:
                    opt.step()
                scaler.update(min(scaler.get_scale() * 1.001, 65536.0))
            else:
                scaler.update(max(scaler.get_scale() * 0.5, 1.0))
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if method.startswith("nwl2"):
                opt.step(loss=loss_accum)
            else:
                opt.step()
        sync()
        wall += time.perf_counter() - t0

        if step % eval_every == 0 or step == num_steps:
            lv, pv = eval_val()
            best_l = min(best_l, lv)
            curve.append({"step": step, "wall_sec": round(wall, 1), "val_loss": lv, "val_ppl": pv, "train_loss": round(loss_accum, 4)})
            print(f"  [{method}] step {step:4d}/{num_steps} | val={lv:.4f} (ppl={pv:.2f}) | tr={loss_accum:.4f} | {1000*wall/step:.1f} ms/st", flush=True)

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "method": method,
        "n_params": n_params,
        "num_steps": num_steps,
        "tokens_per_step": batch_size * grad_accum * seq_len,
        "best_val_loss": best_l,
        "end_val_loss": curve[-1]["val_loss"],
        "end_val_ppl": curve[-1]["val_ppl"],
        "wall_sec": round(wall, 1),
        "ms_per_step": round(1000.0 * wall / num_steps, 2),
        "peak_vram_mb": peak_mb,
        "curve": curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/nwl2-1m.safetensors")
    parser.add_argument("--data-dir", default=os.environ.get("NWL_DATA_DIR", "data"))
    parser.add_argument("--out", default="results/nwl2/long_fineweb_v2.json")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--max-tokens", type=int, default=12_000_000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr", type=float, default=0.018)
    parser.add_argument("--methods", default="adamw_cos,normuon_cos,nwl2_horizon,nwl2_no_horizon")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NWL-2 Long-Horizon FineWeb-Edu Validation | {device} | steps={args.steps} | adam_lr={args.adam_lr} muon_lr={args.muon_lr} ===", flush=True)
    fw = load_fineweb_edu_tokens(args.data_dir, device, max_tokens=args.max_tokens, use_bpe=True)
    print(f"Loaded FineWeb-Edu BPE tokens: {fw['n_tokens']:,} (vocab={fw['vocab_size']})", flush=True)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out = {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "steps": args.steps, "tokens_per_step": args.bs * args.grad_accum * args.seq_len, "results": {}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for m in methods:
        out["results"][m] = run_one(m, fw, args.ckpt, device, args.steps, args.bs, args.seq_len, args.grad_accum, args.seed, args.eval_every, adam_lr=args.adam_lr, muon_lr=args.muon_lr)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
    print(f"\n=== Saved {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
