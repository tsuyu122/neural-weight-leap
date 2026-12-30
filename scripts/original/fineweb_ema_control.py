"""The NorMuon EMA-momentum control (`normuon_ema_018_25`, 4.5599) of
`results/nwl2/fineweb_3000_ema_ablation.json`, 2026-12-27, Tesla T4.

Recovered from the Colab session history. Only changes: imports renamed from `src` to `nwl`, the
tarball unpacking removed and `/content/` paths made relative. Note that the
row-variance EMA is 0.95; the `b2=0.99` of the label is Adam's second beta.
"""

import json, math, os, random, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from nwl.data_v2 import load_fineweb_edu_tokens
from nwl.models_v2 import build_llama_35m
from nwl.spectral import normuon_direction, safe_aspect_scale

device = torch.device("cuda")
fw = load_fineweb_edu_tokens("data", device, max_tokens=25_000_000, use_bpe=True)
tr, va = fw["train"], fw["val"]
seq_len, bs, ga, steps, eval_every = 256, 8, 2, 3000, 250

v_stride = max(1, (va.numel() - seq_len - 1) // 64)
val_x = torch.stack([va[i * v_stride:i * v_stride + seq_len] for i in range(64)])
val_y = torch.stack([va[i * v_stride + 1:i * v_stride + 1 + seq_len] for i in range(64)])

def run_ema_normuon(label: str, muon_lr: float, adam_lr: float, wd: float, adam_b2: float = 0.99, ema_nesterov: bool = True):
    torch.manual_seed(101); np.random.seed(101); random.seed(101)
    model = build_llama_35m(vocab_size=fw["vocab_size"]).to(device)
    muon_p, adam_p = [], []
    for n, p in model.named_parameters():
        ln = n.lower()
        is_eh = ("emb" in ln or "lm_head" in ln or "head" in ln or "router" in ln or ln.endswith("fc2.weight") or ln.endswith("fc_out.weight"))
        (muon_p if (p.ndim >= 2 and not is_eh and p.size(0) >= 8 and p.size(1) >= 8) else adam_p).append(p)
    st = {p: {"m1": torch.zeros_like(p), "m2": torch.zeros_like(p), "v": torch.zeros_like(p), "rv": None} for p in model.parameters()}
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    rng = torch.Generator(device=device).manual_seed(101 + 777)
    offs = torch.arange(seq_len + 1, device=device).unsqueeze(0)

    @torch.no_grad()
    def eval_val():
        model.eval(); tot = 0.0; nb = 0
        for i in range(0, 64, 8):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(val_x[i:i+8])
            tot += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), val_y[i:i+8].reshape(-1)).item()); nb += 1
        lv = tot / nb
        return round(lv, 4), round(math.exp(min(lv, 20.0)), 2)

    l0, p0 = eval_val()
    curve = [{"step": 0, "wall_sec": 0.0, "val_loss": l0, "val_ppl": p0}]
    print(f"\n[{label}] step 0: val={l0:.4f} (ppl={p0:.2f})", flush=True)
    wall = 0.0
    for step in range(1, steps + 1):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if step <= 100:
            mult = max(1e-2, step / 100.0)
        else:
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min((step - 100) / (steps - 100), 1.0)))
        model.train()
        for p in model.parameters(): p.grad = None
        loss_acc = 0.0
        for _ in range(ga):
            starts = torch.randint(0, tr.numel() - seq_len - 1, (bs,), generator=rng, device=device)
            ch = tr[starts.unsqueeze(1) + offs]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(ch[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), ch[:, 1:].reshape(-1)) / ga
            scaler.scale(loss).backward()
            loss_acc += float(loss.detach().item())
        inv_s = 1.0 / max(scaler.get_scale(), 1.0)
        bad = False
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(inv_s)
                if not torch.isfinite(p.grad).all(): bad = True
        if not bad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            with torch.no_grad():
                bc1 = 1.0 - 0.9 ** step
                bc2_m = 1.0 - 0.95 ** step
                bc2_a = 1.0 - adam_b2 ** step
                for p in muon_p:
                    if p.grad is None: continue
                    g = p.grad.float(); s = st[p]
                    if ema_nesterov:
                        s["m2"].mul_(0.95).add_(g, alpha=0.05)
                        g_nes = g + (s["m2"] / bc2_m) * 0.95
                    else:
                        s["m2"].mul_(0.95).add_(g)
                        g_nes = g + s["m2"] * 0.95
                    u, nrv = normuon_direction(g_nes, s["rv"], beta2=0.95, steps=5)
                    s["rv"] = nrv
                    sc = safe_aspect_scale(p.size(0), p.size(1), max_aspect_scale=2.0)
                    lr = muon_lr * mult
                    if wd > 0: p.mul_(1.0 - lr * wd)
                    p.add_(u.to(p.dtype), alpha=-lr * sc)
                for p in adam_p:
                    if p.grad is None: continue
                    g = p.grad.float(); s = st[p]
                    s["m1"].mul_(0.9).add_(g, alpha=0.1)
                    s["v"].mul_(adam_b2).addcmul_(g, g, value=1.0 - adam_b2)
                    lr = adam_lr * mult
                    if wd > 0: p.mul_(1.0 - lr * wd)
                    p.addcdiv_(s["m1"] / bc1, ((s["v"] / bc2_a).sqrt() + 1e-8), value=-lr)
            scaler.update(min(scaler.get_scale() * 1.001, 65536.0))
        else:
            scaler.update(max(scaler.get_scale() * 0.5, 1.0))
        torch.cuda.synchronize(); wall += time.perf_counter() - t0
        if step % eval_every == 0 or step == steps:
            lv, pv = eval_val()
            curve.append({"step": step, "wall_sec": round(wall, 1), "val_loss": lv, "val_ppl": pv})
            print(f"  [{label}] step {step:4d}/{steps} | val={lv:.4f} (ppl={pv:.2f}) | {1000*wall/step:.1f} ms/st", flush=True)
    del model, st; torch.cuda.empty_cache()
    return {"label": label, "end_val_loss": curve[-1]["val_loss"], "end_val_ppl": curve[-1]["val_ppl"], "wall_sec": round(wall, 1), "ms_per_step": round(1000*wall/steps, 2), "curve": curve}

out = {
    "gpu": torch.cuda.get_device_name(0),
    "results": {
        "normuon_ema_018_25": run_ema_normuon("normuon_ema_018_25", muon_lr=0.018, adam_lr=0.0025, wd=0.05, adam_b2=0.99, ema_nesterov=True),
        "normuon_ema_022_25_wd1e4": run_ema_normuon("normuon_ema_022_25_wd1e4", muon_lr=0.022, adam_lr=0.0025, wd=1e-4, adam_b2=0.99, ema_nesterov=True),
    },
}
with open("long_fineweb_ema_abl.json", "w") as f:
    json.dump(out, f, indent=2)
print("\n=== Saved long_fineweb_ema_abl.json ===", flush=True)
