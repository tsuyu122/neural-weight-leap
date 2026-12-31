"""Shared pieces of the weight-decay variant experiment: the NorMuon-EMA control and the release criterion.

See `scripts/VARIANT.md`.
"""

import statistics

import torch

from nwl.spectral import NorMuonAdamW, build_normuon_optimizer, normuon_direction, safe_aspect_scale

# FineWeb-Edu 3000-step result of the original control run (results/nwl/fineweb_3000_ema_ablation.json,
# `normuon_ema_018_25`, a single seed).
REFERENCE_FINEWEB_LOSS = 4.5599
REQUIRED_SEEDS = 3
MAX_REGRESSION = 0.01
MAX_OVERHEAD_GROWTH = 0.10


class NorMuonEMA(NorMuonAdamW):
    """NorMuon with `g_nes = g + momentum * EMA(g)` (bias-corrected), the form NWL uses.

    Same rule as `scripts/original/fineweb_ema_control.py`, which produced `normuon_ema_018_25`:
    the row-variance EMA is 0.95 and the 0.99 in the run label is Adam's second beta.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        groups = self.param_groups
        for group in groups:
            if not group["use_muon"]:
                continue
            beta, lr, wd = group["muon_momentum"], group["muon_lr"], group["muon_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if "ema" not in st:
                    st["ema"], st["t"] = torch.zeros_like(g), 0
                st["t"] += 1
                st["ema"].mul_(beta).add_(g, alpha=1.0 - beta)
                g_nes = g + st["ema"] * (beta / (1.0 - beta ** st["t"]))
                g_2d = g_nes.view(g_nes.shape[0], -1) if g_nes.ndim > 2 else g_nes
                u, st["row_var"] = normuon_direction(g_2d, st.get("row_var"), beta2=group["muon_beta2"], steps=group["ns_steps"])
                scale = safe_aspect_scale(g_2d.size(0), g_2d.size(1), max_aspect_scale=group["max_aspect_scale"])
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u.to(p.dtype).view_as(p), alpha=-lr * scale)
        # The AdamW groups are unchanged: let the parent update only those.
        self.param_groups = [g for g in groups if not g["use_muon"]]
        try:
            super().step()
        finally:
            self.param_groups = groups
        return loss


def build_normuon_ema(model, muon_lr=0.018, adam_lr=0.0025, wd=0.05, adam_beta2=0.99, ns_steps=5) -> NorMuonEMA:
    base = build_normuon_optimizer(model, muon_lr=muon_lr, adam_lr=adam_lr, wd=wd, ns_steps=ns_steps)
    groups = [{"params": g["params"], "use_muon": g["use_muon"]} for g in base.param_groups]
    return NorMuonEMA(groups, muon_lr=muon_lr, muon_beta2=0.95, muon_wd=wd, adam_lr=adam_lr,
                      adam_betas=(0.9, adam_beta2),
                      adam_wd=wd, ns_steps=ns_steps)


def verdict(fineweb: dict, multiarch: dict, qlora: dict, overhead: dict) -> dict:
    """Apply the weight-decay variant release criterion.

    fineweb:   {arm: {seed: end_val_loss}}
    multiarch: {arm: {task: mean final loss}}
    qlora:     {arm: {method: best val loss}}
    overhead:  {arm: {model: optimizer step ms}}
    Arms used: "nwl", "variant", "control". Missing data never passes.
    """
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "ok": ok, "detail": detail})

    new = fineweb.get("variant", {})
    ctl = fineweb.get("control", {})
    if len(new) < REQUIRED_SEEDS or not set(new) <= set(ctl):
        add("fineweb", None, f"need {REQUIRED_SEEDS} seeds for variant and the control on the same seeds")
    else:
        mean, std = statistics.mean(new.values()), statistics.stdev(new.values())
        limit = REFERENCE_FINEWEB_LOSS - 2 * std
        add("fineweb_vs_reference", mean < limit, f"mean={mean:.4f} std={std:.4f} must be < {limit:.4f}")
        ctl_mean = statistics.mean(ctl[s] for s in new)
        add("fineweb_vs_control_rerun", mean < ctl_mean - 2 * std, f"mean={mean:.4f} control={ctl_mean:.4f} std={std:.4f}")

    for part, data, limit in (("multiarch", multiarch, MAX_REGRESSION), ("qlora", qlora, MAX_REGRESSION),
                              ("overhead", overhead, MAX_OVERHEAD_GROWTH)):
        old, new = data.get("nwl", {}), data.get("variant", {})
        if not old or set(old) != set(new):
            add(part, None, "missing results for nwl or variant")
            continue
        for key in sorted(old):
            change = new[key] / old[key] - 1.0
            add(f"{part}:{key}", change <= limit, f"{old[key]:.4f} -> {new[key]:.4f} ({change:+.2%}, limit +{limit:.0%})")

    if any(c["ok"] is False for c in checks):
        status = "fail"
    elif any(c["ok"] is None for c in checks):
        status = "incomplete"
    else:
        status = "pass"
    return {"status": status, "checks": checks}
