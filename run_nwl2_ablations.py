"""
NWL-2 Phase 2 Controlled Ablations (`run_nwl2_ablations.py`)
====================================================================
Cleanly isolates EVERY new NWL-2 component on Tesla T4 (3 seeds each):
  1. `A1_small_base`:   d=80,  1 blk, no cautious, no spec_cond, pool K=6
  2. `A2_scaled_base`:  d=192, 2 blk, no cautious, no spec_cond, pool K=6
  3. `A3_cautious_sc`:  d=192, 2 blk, + cautious + spec_cond,    pool K=6
  4. `A4_long_unroll`:  d=192, 2 blk, + cautious + spec_cond,    pool K=10, no anchor
  5. `A5_with_anchor`:  d=192, 2 blk, + cautious + spec_cond,    pool K=8, anchor=0.15

Evaluated against tuned baselines (`AdamW` + `NorMuon fixed 0.015` + `NorMuon CosineLR 0.018`) on:
  - `YOCO-Medium 13.5M` (Alice unseen, 150st AND 1,000st with total_steps + total_steps=None!)
  - `SparseMoE-Large 8.27M` (Alice unseen, 120st)
  - `ResNetTiny 4.0M` (CIFAR-10, 120st)
  - `ViT-Tiny 2.9M` (CIFAR-10 unseen ViT, 120st)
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
from torch.func import functional_call

from run_nwl1 import build_proxy_soup
from nwl.data_v2 import load_alice_corpus, make_quad_spec
from nwl.datasets import load_cifar10, load_fashion_mnist, load_tiny_shakespeare, make_cls_fns, make_lm_fns
from nwl.models import ResNetTiny, YOCOLanguageModel
from nwl.models_v2 import build_llama_proxy, build_vit_cifar, build_vit_proxy
from nwl.models_v4 import LoRAAdaptedLM, build_sparse_moe_large
from nwl.nwl2 import NWL2, NWL2Config, save_nwl2_checkpoint, train_nwl2_persistent_pool
from nwl.spectral import build_normuon_optimizer


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_paired_lm_val(tok_src: torch.Tensor, seq_len: int, bs: int, n_batches: int, device: torch.device):
    n_src = tok_src.size(0)
    def vfl(model, pdict, probe_key):
        g = torch.Generator(device=device).manual_seed(int(probe_key))
        offs = torch.arange(seq_len + 1, device=device).unsqueeze(0)
        tot = torch.zeros((), device=device)
        for _ in range(n_batches):
            starts = torch.randint(0, n_src - seq_len - 1, (bs,), generator=g, device=device)
            toks = tok_src[starts.unsqueeze(1) + offs]
            logits = functional_call(model, pdict, (toks[:, :-1],))
            tot = tot + F.cross_entropy(logits.reshape(-1, logits.size(-1)), toks[:, 1:].reshape(-1))
        return tot / n_batches
    return vfl


def _make_paired_cls_val(ds: dict, bs: int, n_batches: int, device: torch.device):
    X_src, y_src = ds["probe_X"], ds["probe_y"]
    n_src = X_src.size(0)
    def vfl(model, pdict, probe_key):
        g = torch.Generator(device=device).manual_seed(int(probe_key))
        tot = torch.zeros((), device=device)
        for _ in range(n_batches):
            idx = torch.randint(0, n_src, (bs,), generator=g, device=device)
            logits = functional_call(model, pdict, (X_src[idx],))
            tot = tot + F.cross_entropy(logits, y_src[idx])
        return tot / n_batches
    return vfl


def _make_paired_ae_val(ds: dict, bs: int, n_batches: int, device: torch.device):
    X_src = ds["probe_X"]
    n_src = X_src.size(0)
    def vfl(model, pdict, probe_key):
        g = torch.Generator(device=device).manual_seed(int(probe_key))
        tot = torch.zeros((), device=device)
        for _ in range(n_batches):
            idx = torch.randint(0, n_src, (bs,), generator=g, device=device)
            clean = X_src[idx]
            noise = torch.randn(clean.shape, generator=g, device=device, dtype=clean.dtype) * 0.25
            recon = functional_call(model, pdict, (clean + noise,))
            tot = tot + F.mse_loss(recon, clean)
        return tot / n_batches
    return vfl


def build_proxy_soup_v2(fmnist, shkspr, device: torch.device, paired_val: bool = False):
    """2nd-gen diverse proxy soup: DenseGQA, HybridO1MoD, SparseMoE, LlamaMini, LoRA r=8/16/32, CompactCNN, ViTTiny, ConvAE, IllCondQuad."""
    soup = build_proxy_soup(fmnist, shkspr, device)
    vs = shkspr["vocab_size"]
    lm_tpl = [s for s in soup if s["name"] == "DenseGQA"][0]
    lora_tpl = [s for s in soup if s["name"] == "LoRA-LM"][0]
    cls_tpl = [s for s in soup if s["name"] == "CompactCNN"][0]

    from nwl.models import YOCOLanguageModel
    soup.append({"name": "YOCO-Mini", "factory": lambda: YOCOLanguageModel(vocab_size=vs, dim=128, n_self=2, n_cross=2, n_heads=4), "make_fns": lm_tpl["make_fns"], "func_loss": lm_tpl["func_loss"], "val_func_loss": lm_tpl["val_func_loss"]})
    soup.append({"name": "LlamaMini", "factory": lambda: build_llama_proxy(vs), "make_fns": lm_tpl["make_fns"], "func_loss": lm_tpl["func_loss"], "val_func_loss": lm_tpl["val_func_loss"]})
    soup.append({"name": "LoRA-LM-r8", "factory": lambda: LoRAAdaptedLM(vocab_size=vs, d=128, n_layers=3, r=8), "make_fns": lora_tpl["make_fns"], "func_loss": lora_tpl["func_loss"], "val_func_loss": lora_tpl["val_func_loss"]})
    soup.append({"name": "LoRA-LM-r32", "factory": lambda: LoRAAdaptedLM(vocab_size=vs, d=128, n_layers=3, r=32), "make_fns": lora_tpl["make_fns"], "func_loss": lora_tpl["func_loss"], "val_func_loss": lora_tpl["val_func_loss"]})
    soup.append({"name": "ViT-Proxy", "factory": lambda: build_vit_proxy(), "make_fns": cls_tpl["make_fns"], "func_loss": cls_tpl["func_loss"], "val_func_loss": cls_tpl["val_func_loss"]})
    soup.append(make_quad_spec(rows=96, cols=96, log_kappa=3.5, noise_scale=0.05))

    if paired_val:
        p_lm = _make_paired_lm_val(shkspr["probe"], seq_len=64, bs=16, n_batches=2, device=device)
        p_cls = _make_paired_cls_val(fmnist, bs=64, n_batches=2, device=device)
        p_ae = _make_paired_ae_val(fmnist, bs=64, n_batches=2, device=device)
        for sp in soup:
            nm = sp["name"]
            if nm.startswith("Quad-"):
                continue
            elif "CNN" in nm or "ViT" in nm or "ResNet" in nm:
                sp["val_func_loss"] = p_cls
            elif "AE" in nm:
                sp["val_func_loss"] = p_ae
            else:
                sp["val_func_loss"] = p_lm
    return soup


def build_proxy_soup_v27(fmnist, shkspr, device: torch.device, paired_val: bool = True):
    """Extended soup: adds ResNetProxy (skip-conv GNResBlock) + SparseMoE-8E (matching SparseMoE-Large routing)."""
    from nwl.models import ResNetProxy
    from nwl.models_v4 import SparseMoETransformer
    soup = build_proxy_soup_v2(fmnist, shkspr, device, paired_val=False)
    vs = shkspr["vocab_size"]
    lm_tpl = [s for s in soup if s["name"] == "DenseGQA"][0]
    cls_tpl = [s for s in soup if s["name"] == "CompactCNN"][0]
    soup.append({"name": "ResNet-Proxy", "factory": lambda: ResNetProxy(num_classes=10), "make_fns": cls_tpl["make_fns"], "func_loss": cls_tpl["func_loss"], "val_func_loss": cls_tpl["val_func_loss"]})
    soup.append({"name": "SparseMoE-8E", "factory": lambda: SparseMoETransformer(vocab_size=vs, d=128, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=8, expert_hidden=64, max_seq=128), "make_fns": lm_tpl["make_fns"], "func_loss": lm_tpl["func_loss"], "val_func_loss": lm_tpl["val_func_loss"]})
    if paired_val:
        p_lm = _make_paired_lm_val(shkspr["probe"], seq_len=64, bs=16, n_batches=2, device=device)
        p_cls = _make_paired_cls_val(fmnist, bs=64, n_batches=2, device=device)
        p_ae = _make_paired_ae_val(fmnist, bs=64, n_batches=2, device=device)
        for sp in soup:
            nm = sp["name"]
            if nm.startswith("Quad-"):
                continue
            elif "CNN" in nm or "ViT" in nm or "ResNet" in nm:
                sp["val_func_loss"] = p_cls
            elif "AE" in nm:
                sp["val_func_loss"] = p_ae
            else:
                sp["val_func_loss"] = p_lm
    return soup


def eval_run(make_m, make_f, method: str, editor, device, num_steps: int, seed: int, lr: float = 1e-3, cosine: bool = False, total_steps=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = make_m().to(device)
    sfn, _, vfn = make_f(seed)
    has_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    use_amp = (device.type == "cuda")

    opt = None
    base_lrs = []
    if method == "adamw":
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        base_lrs = [lr]
    elif method == "normuon":
        adam_lr = 0.0025 if cosine else lr * 0.15
        opt = build_normuon_optimizer(model, muon_lr=lr, adam_lr=adam_lr, wd=1e-4, ns_steps=5)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "normuon_ema":
        from scripts.nwl25_common import build_normuon_ema
        opt = build_normuon_ema(model, muon_lr=lr, adam_lr=0.0025, wd=0.05, adam_beta2=0.99)
        base_lrs = [(g["muon_lr"] if g["use_muon"] else g["adam_lr"]) for g in opt.param_groups]
    elif method == "nwl2":
        opt = NWL2(model, editor=editor, lr_mult=1.0, total_steps=total_steps)
    else:
        raise ValueError(method)

    sync()
    t0 = time.perf_counter()
    best_loss = 999.0
    for step in range(1, num_steps + 1):
        if cosine and method in ("adamw", "normuon", "normuon_ema"):
            prog = min(float(step) / float(max(num_steps, 1)), 1.0)
            mult = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g, blr in zip(opt.param_groups, base_lrs):
                if g.get("use_muon", False):
                    g["muon_lr"] = blr * mult
                elif "adam_lr" in g:
                    g["adam_lr"] = blr * mult
                else:
                    g["lr"] = blr * mult
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = sfn(model, step)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if method == "nwl2":
            opt.step(loss=loss)
        else:
            opt.step()
        if num_steps >= 500 and (step % 250 == 0 or step == num_steps):
            v_mid = vfn(model)
            best_loss = min(best_loss, v_mid["loss"])
    sync()
    wall = time.perf_counter() - t0
    final_v = vfn(model)
    best_loss = min(best_loss, final_v["loss"])
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "loss": round(final_v["loss"], 4),
        "best_loss": round(best_loss, 4),
        "ppl": round(final_v["ppl"], 2) if final_v.get("ppl") is not None else None,
        "acc": round(final_v["acc"], 4) if final_v.get("acc") is not None else None,
        "ms_per_step": round(1000.0 * wall / num_steps, 2),
    }


def summarize(runs):
    losses = [r["loss"] for r in runs]
    bests = [r["best_loss"] for r in runs]
    out = {
        "loss_mean": round(float(np.mean(losses)), 4),
        "loss_std": round(float(np.std(losses)), 4),
        "best_mean": round(float(np.mean(bests)), 4),
        "ms_mean": round(float(np.mean([r["ms_per_step"] for r in runs])), 2),
        "runs": runs,
    }
    if runs[0]["ppl"] is not None:
        out["ppl_mean"] = round(float(np.mean([r["ppl"] for r in runs])), 2)
    if runs[0]["acc"] is not None:
        out["acc_mean"] = round(float(np.mean([r["acc"] for r in runs])), 4)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.environ.get("NWL_DATA_DIR", "data"))
    parser.add_argument("--out", default="results/nwl2/nwl2_ablations.json")
    parser.add_argument("--save-dir", default="checkpoints/nwl2_abl_ckpts")
    parser.add_argument("--seeds", default="101,202,303")
    parser.add_argument("--only", default="all")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"=== NWL-2 Phase 2 Ablations | {device} | seeds={seeds} ===", flush=True)

    fmnist = load_fashion_mnist(args.data_dir, device)
    shkspr = load_tiny_shakespeare(args.data_dir, device)
    alice = load_alice_corpus(args.data_dir, device)
    cifar = load_cifar10(args.data_dir, device)
    soup = build_proxy_soup_v2(fmnist, shkspr, device)

    results = {"device": str(device), "seeds": seeds, "baselines": {}, "ablations": {}}

    # Fast reference baselines (evaluated once!)
    eval_tasks = [
        ("YOCO_Alice_150", lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6), lambda s: make_lm_fns(alice, 16, 128, device, s), 150, 1e-3),
        ("MoE_Alice_120", lambda: build_sparse_moe_large(vocab_size=256), lambda s: make_lm_fns(alice, 16, 64, device, s), 120, 1e-3),
        ("ResNet_CIFAR_120", lambda: ResNetTiny(num_classes=10), lambda s: make_cls_fns(cifar, 64, device, s), 120, 1.5e-3),
        ("ViT_CIFAR_120", lambda: build_vit_cifar(), lambda s: make_cls_fns(cifar, 64, device, s), 120, 1e-3),
        ("YOCO_Alice_1000", lambda: YOCOLanguageModel(vocab_size=256, dim=384, n_self=4, n_cross=4, n_heads=6), lambda s: make_lm_fns(alice, 16, 128, device, s), 1000, 1e-3),
    ]

    if args.only in ("all", "baselines"):
        print("\n--- Baselines (3 seeds, 1 seed for 1000st) ---", flush=True)
        for tn, mm, mf, ns, alr in eval_tasks:
            sd_use = seeds[:1] if ns >= 1000 else seeds
            results["baselines"][tn] = {}
            for lbl, mth, lr_v, cos in [
                ("AdamW_Cos", "adamw", alr, True),
                ("NorMuon_fixed_0.015", "normuon", 0.015, False),
                ("NorMuon_Cos_0.018", "normuon", 0.018, True),
            ]:
                runs = [eval_run(mm, mf, mth, None, device, ns, s, lr=lr_v, cosine=cos) for s in sd_use]
                sm = summarize(runs)
                results["baselines"][tn][lbl] = sm
                print(f"  [BASE] {tn:<18} | {lbl:<20} | loss={sm['loss_mean']:.4f} (best={sm['best_mean']:.4f}) | {sm['ms_mean']:5.1f} ms/st", flush=True)

    # Ablation matrix (quick ~5-7 min each on T4, staggered pool ages 0..900!)
    abl_specs = [
        ("B1_small_fixed",  NWL2Config(d_tensor=80,  n_blocks=1, n_heads=4, use_cautious=False, use_spectral_cond=False), 140, 180, 6, 0.0),
        ("B2_scaled_fixed", NWL2Config(d_tensor=192, n_blocks=2, n_heads=6, use_cautious=False, use_spectral_cond=False), 140, 180, 6, 0.0),
        ("B3_cautious_sc",  NWL2Config(d_tensor=192, n_blocks=2, n_heads=6, use_cautious=True,  use_spectral_cond=True),  140, 180, 6, 0.0),
        ("B4_caut_anchor",  NWL2Config(d_tensor=192, n_blocks=2, n_heads=6, use_cautious=True,  use_spectral_cond=True),  140, 180, 8, 0.25),
    ]

    for aname, cfg, sa, sb, kunroll, anchor in abl_specs:
        if args.only not in ("all", aname):
            continue
        print(f"\n=== Training Ablation {aname} ===", flush=True)
        editor, hist = train_nwl2_persistent_pool(
            soup, device=device, config=cfg,
            stage_a_iters=sa, pool_size=12, pool_meta_steps=sb,
            unroll_steps=kunroll, prob_no_horizon=0.5, late_decay_anchor=anchor,
            lr_meta=6e-4, seed=42, verbose=True,
        )
        ckpt_p = os.path.join(args.save_dir, f"{aname}.safetensors")
        save_nwl2_checkpoint(editor, ckpt_p, {"ablation": aname, "hist_summary": {"train_sec": hist["train_sec"], "resets": hist["resets"], "lr_2d": hist["lr_2d"], "lr_low_rank": hist["lr_low_rank"]}})
        editor.eval()

        a_res = {"n_params": hist["n_params"], "train_sec": hist["train_sec"], "resets": hist["resets"], "tasks": {}}
        for tn, mm, mf, ns, _ in eval_tasks:
            sd_use = seeds[:1] if ns >= 1000 else seeds
            runs = [eval_run(mm, mf, "nwl2", editor, device, ns, s, total_steps=ns) for s in sd_use]
            sm = summarize(runs)
            a_res["tasks"][tn] = sm
            print(f"  [{aname}] {tn:<18} | loss={sm['loss_mean']:.4f} (best={sm['best_mean']:.4f}) | {sm['ms_mean']:5.1f} ms/st", flush=True)
        # Also test total_steps=None on YOCO_Alice_1000!
        r_nh = [eval_run(eval_tasks[-1][1], eval_tasks[-1][2], "nwl2", editor, device, 1000, seeds[0], total_steps=None)]
        sm_nh = summarize(r_nh)
        a_res["tasks"]["YOCO_Alice_1000_noH"] = sm_nh
        print(f"  [{aname}] YOCO_1000 (noH!)   | loss={sm_nh['loss_mean']:.4f} (best={sm_nh['best_mean']:.4f}) | {sm_nh['ms_mean']:5.1f} ms/st", flush=True)

        results["ablations"][aname] = a_res
        del editor
        torch.cuda.empty_cache()

        # Save incrementally after every ablation!
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Saved {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
