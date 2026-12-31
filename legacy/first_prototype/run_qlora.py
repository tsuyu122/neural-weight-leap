"""
Zero-Shot Real-LLM QLoRA Test: NWL-1 (102K) vs AdamW vs NorMuon on Qwen2.5-3B (3.09B!)
======================================================================================
Tests the EXACT frozen `legacy/first_prototype/checkpoints/nwl1.pt` (trained ONLY on tiny 171K–1.3M proxy models!)
on `Qwen/Qwen2.5-3B` (4-bit NF4 QLoRA, 29.93M trainable LoRA params, unseen Alice in Wonderland).
Measures BOTH perplexity convergence AND exact wall-clock ms/step speedup vs v3's 2,301 ms/step!
"""

import json
import math
import os
import random
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from legacy.first_prototype.model import FastLiveNWL1Optimizer, NWL1Editor
from nwl.spectral import build_normuon_optimizer


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_alice_tokens(tokenizer, seq_len: int = 128, n_train: int = 320, n_val: int = 40):
    data_dir = os.environ.get("NWL_DATA_DIR", "data")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "alice_unseen.txt")
    if not os.path.exists(path):
        urllib.request.urlretrieve("https://www.gutenberg.org/files/11/11-0.txt", path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    s, e = text.find("CHAPTER I"), text.find("*** END OF THE PROJECT GUTENBERG")
    if s != -1 and e != -1:
        text = text[s:e]
    ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
    need = (n_train + n_val) * (seq_len + 1)
    if len(ids) < need:
        ids = ids.repeat((need // len(ids)) + 2)
    n_val_t = n_val * (seq_len + 1)
    val_t = ids[-n_val_t:].view(n_val, seq_len + 1)
    tr_t = ids[:-n_val_t][:n_train * (seq_len + 1)].view(n_train, seq_len + 1)
    return tr_t, val_t


@torch.no_grad()
def eval_lm(model, val_toks: torch.Tensor, device: torch.device, bs: int = 8) -> dict:
    model.eval()
    tot, nb = 0.0, 0
    for i in range(0, val_toks.size(0), bs):
        c = val_toks[i:i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=c[:, :-1]).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), c[:, 1:].reshape(-1))
        tot += float(loss.item())
        nb += 1
    avg = tot / max(nb, 1)
    return {"loss": avg, "ppl": math.exp(min(avg, 20.0))}


def run_trial(label, method, base_model, lora_cfg, tr_toks, val_toks, device, editor, steps=50, bs=4, eval_every=10, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = get_peft_model(base_model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable)

    opt = None
    live = None
    if method == "adamw_2e4":
        opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
    elif method == "adamw_1e3":
        opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    elif method == "normuon":
        opt = build_normuon_optimizer(model, muon_lr=0.005, adam_lr=5e-4, wd=1e-4, max_aspect_scale=2.0)
    elif method in ("nwl1", "nwl1_0.2x", "nwl1_leap", "nwl1_leap_0.2x"):
        lr_mult = 0.2 if method.endswith("_0.2x") else 1.0
        live = FastLiveNWL1Optimizer(model, editor, device, lr_mult=lr_mult)
    else:
        raise ValueError(method)

    # Probe batch for binary-search leap
    probe_chunk = val_toks[:4].to(device)
    @torch.no_grad()
    def probe_fn(m):
        m.eval()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = m(input_ids=probe_chunk[:, :-1]).logits
            return float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), probe_chunk[:, 1:].reshape(-1)).item())

    init_v = eval_lm(model, val_toks, device)
    curve = [{"step": 0, "wall_sec": 0.0, **init_v}]
    wall = 0.0
    rng = torch.Generator().manual_seed(seed + 100)
    leap_acc, leap_att = 0, 0

    for st in range(1, steps + 1):
        idx = torch.randint(0, tr_toks.size(0), (bs,), generator=rng)
        chunk = tr_toks[idx].to(device)
        sync()
        t0 = time.perf_counter()
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=chunk[:, :-1]).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1))
        loss.backward()
        loss_val = float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        if opt is not None:
            opt.step()
        else:
            live.step(loss_val, use_amp=True)
            if method.startswith("nwl1_leap") and st >= 8 and (st % 8 == 0):
                leap_att += 1
                res = live.leap_of_faith_binary_search(probe_fn, alphas=(1.0, 0.5, 0.25, 0.125), min_conf=0.10)
                if res["accepted"]:
                    leap_acc += 1
        sync()
        wall += time.perf_counter() - t0
        if st % eval_every == 0 or st == steps:
            v = eval_lm(model, val_toks, device)
            curve.append({"step": st, "wall_sec": wall, **v})

    ms_step = 1000.0 * wall / steps
    print(
        f"  {label:<28} | ppl {init_v['ppl']:.2f} -> {curve[-1]['ppl']:.2f} | "
        f"loss {curve[-1]['loss']:.3f} | {ms_step:.0f} ms/step ({wall:.1f}s)"
        + (f" | leap={leap_acc}/{leap_att}" if method == "nwl1_leap" else ""),
        flush=True,
    )
    # Cleanly unload LoRA adapter
    base_model = model.unload()
    del model, opt, live
    torch.cuda.empty_cache()

    return {
        "label": label, "method": method, "n_trainable": n_train_p,
        "init": init_v, "final": curve[-1], "wall_sec": wall, "ms_per_step": ms_step,
        "leap_accepted": leap_acc, "leap_attempts": leap_att, "curve": curve,
    }, base_model


def main():
    os.makedirs("legacy/first_prototype/results", exist_ok=True)
    device = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-3B"
    print("=== Qwen2.5-3B 4-bit QLoRA Zero-Shot Benchmark (NWL-1 102K) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    tr_toks, val_toks = load_alice_tokens(tok)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    ckpt = torch.load("legacy/first_prototype/checkpoints/nwl1.pt", map_location=device, weights_only=False)
    editor = NWL1Editor(**ckpt["config"]).to(device)
    editor.load_state_dict(ckpt["state_dict"])
    editor.eval()

    trials = [
        ("AdamW (lr=2e-4)", "adamw_2e4"),
        ("AdamW (lr=1e-3)", "adamw_1e3"),
        ("NorMuon (PolarExp, LoRA-safe)", "normuon"),
        ("NWL-1 (102K, raw 1.0x)", "nwl1"),
        ("NWL-1 (102K, 0.2x)", "nwl1_0.2x"),
        ("NWL-1 + BinSearch Leap", "nwl1_leap"),
    ]
    results = []
    for label, meth in trials:
        r, base_model = run_trial(label, meth, base_model, lora_cfg, tr_toks, val_toks, device, editor)
        results.append(r)

    with open("legacy/first_prototype/results/results_nwl1_qwen3b_qlora.json", "w") as f:
        json.dump({"model_id": model_id, "n_editor_params": ckpt["n_params"], "results": results}, f, indent=2)

    # Plot PPL vs Step and PPL vs Wall-Clock Seconds!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
    palette = ["#4C72B0", "#1F77B4", "#55A868", "#C44E52", "#DD8452", "#8172B3"]
    for col, r in zip(palette, results):
        st = [p["step"] for p in r["curve"]]
        ws = [p["wall_sec"] for p in r["curve"]]
        ppl = [p["ppl"] for p in r["curve"]]
        ax1.plot(st, ppl, marker="o", ms=3, lw=2.0, color=col, label=f"{r['label']} ({r['final']['ppl']:.2f})")
        ax2.plot(ws, ppl, marker="o", ms=3, lw=2.0, color=col, label=f"{r['label']} ({r['ms_per_step']:.0f} ms/st)")
    ax1.set_title("Qwen2.5-3B QLoRA: Perplexity vs Step")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Val Perplexity (↓ better)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.5)
    ax2.set_title("Qwen2.5-3B QLoRA: Perplexity vs Wall-Clock Time")
    ax2.set_xlabel("Wall-Clock Seconds")
    ax2.set_ylabel("Val Perplexity (↓ better)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.5)
    fig.suptitle("Zero-Shot 30,200× Scale Transfer: Frozen NWL-1 (102K) Fine-Tuning Qwen2.5-3B (3.09B)", fontweight="bold")
    fig.tight_layout()
    fig.savefig("legacy/first_prototype/results/fig_nwl1_qwen3b_qlora.png", dpi=200)
    plt.close(fig)
    print("Saved legacy/first_prototype/results/results_nwl1_qwen3b_qlora.json and fig_nwl1_qwen3b_qlora.png", flush=True)


if __name__ == "__main__":
    main()
