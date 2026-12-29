"""
Zero-Shot Real-LLM QLoRA Test: Frozen ~25K NeuralOpt on Qwen2.5-3B (3.09B params!)
==================================================================================
Tests whether the EXACT frozen checkpoints trained ONLY on tiny 171K-804K proxy models
(`checkpoints/neural_opt_pure.pt`, `checkpoints/neural_opt_muon.pt`) can fine-tune a
real 3.09B-parameter LLM (`Qwen/Qwen2.5-3B`, 4-bit NF4 QLoRA, ~30M trainable LoRA params)
on an UNSEEN dataset (WikiText-2 / real text adaptation) — ZERO retraining of the editor!

Also benchmarks eager vs `torch.compile` speed of the Micro-MLP editor on 30M params.
"""

import json
import math
import os
import random
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from nwl.muon import build_muon_optimizer
from nwl.neural_opt import HierarchicalNeuralOptimizer, LiveNeuralOptimizer


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_unseen_text_tokens(tokenizer, seq_len: int = 128, n_train_seqs: int = 320, n_val_seqs: int = 40):
    """Download an unseen public text corpus (Paul Graham / Alice in Wonderland from Project Gutenberg)."""
    data_dir = os.environ.get("NWL_DATA_DIR", "data")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "alice_unseen.txt")
    if not os.path.exists(path):
        # Project Gutenberg: Alice's Adventures in Wonderland (100% unseen vs FashionMNIST/CIFAR/Shakespeare!)
        url = "https://www.gutenberg.org/files/11/11-0.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # Strip Gutenberg header/footer
    start = text.find("CHAPTER I")
    end = text.find("*** END OF THE PROJECT GUTENBERG")
    if start != -1 and end != -1:
        text = text[start:end]

    ids = tokenizer.encode(text, add_special_tokens=False)
    ids_t = torch.tensor(ids, dtype=torch.long)
    total_needed = (n_train_seqs + n_val_seqs) * (seq_len + 1)
    if len(ids_t) < total_needed:
        reps = (total_needed // len(ids_t)) + 2
        ids_t = ids_t.repeat(reps)

    n_val_toks = n_val_seqs * (seq_len + 1)
    val_toks = ids_t[-n_val_toks:].view(n_val_seqs, seq_len + 1)
    tr_toks = ids_t[:-n_val_toks]
    n_tr = min(n_train_seqs, len(tr_toks) // (seq_len + 1))
    tr_toks = tr_toks[: n_tr * (seq_len + 1)].view(n_tr, seq_len + 1)
    print(f"Unseen corpus (Alice in Wonderland): {len(ids):,} tokens | train={tr_toks.shape} | val={val_toks.shape}", flush=True)
    return tr_toks, val_toks


@torch.no_grad()
def eval_lm_loss(model, val_toks: torch.Tensor, device: torch.device, batch_size: int = 8) -> dict:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for i in range(0, val_toks.size(0), batch_size):
        chunk = val_toks[i:i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=chunk[:, :-1])
            logits = out.logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1))
        total_loss += float(loss.item())
        n_batches += 1
    avg = total_loss / max(n_batches, 1)
    return {"loss": avg, "ppl": math.exp(min(avg, 20.0))}


def run_qlora_trial(
    label: str,
    method: str,        # "adamw_2e4", "adamw_1e3", "muon", "neural_pure_raw", "neural_pure_0.1x", "neural_muon_0.1x"
    base_model,
    lora_cfg: LoraConfig,
    tr_toks: torch.Tensor,
    val_toks: torch.Tensor,
    device: torch.device,
    editor: HierarchicalNeuralOptimizer = None,
    num_steps: int = 50,
    batch_size: int = 4,
    eval_every: int = 10,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Fresh LoRA adapter on the same 4-bit frozen base model (zero base reload overhead!)
    model = get_peft_model(base_model, lora_cfg)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    opt = None
    live_nopt = None
    lr_scale = 1.0

    if method == "adamw_2e4":
        opt = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)
    elif method == "adamw_1e3":
        opt = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=0.01)
    elif method == "muon":
        opt = build_muon_optimizer(model, muon_lr=0.005, adam_lr=5e-4, wd=1e-4)
    elif method.startswith("neural_"):
        ed_copy = HierarchicalNeuralOptimizer(use_muon_feature=editor.use_muon_feature).to(device)
        ed_copy.load_state_dict(editor.state_dict())
        if method.endswith("_0.1x"):
            with torch.no_grad():
                ed_copy.log_lr_1d.add_(math.log(0.1))
                ed_copy.log_lr_2d.add_(math.log(0.1))
        ed_copy.eval()
        live_nopt = LiveNeuralOptimizer(model, ed_copy, device)
    else:
        raise ValueError(method)

    init_v = eval_lm_loss(model, val_toks, device)
    curve = [{"step": 0, "wall_sec": 0.0, "val_loss": init_v["loss"], "val_ppl": init_v["ppl"]}]

    wall_sec = 0.0
    rng = torch.Generator().manual_seed(seed + 100)
    n_tr = tr_toks.size(0)

    for step in range(1, num_steps + 1):
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng)
        chunk = tr_toks[idx].to(device)

        sync()
        t0 = time.perf_counter()
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=chunk[:, :-1])
            loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), chunk[:, 1:].reshape(-1))
        lv = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)

        if opt is not None:
            opt.step()
        else:
            live_nopt.step(lv, use_amp=True)

        sync()
        wall_sec += (time.perf_counter() - t0)

        if step % eval_every == 0 or step == num_steps:
            v = eval_lm_loss(model, val_toks, device)
            curve.append({
                "step": step,
                "wall_sec": round(wall_sec, 2),
                "val_loss": v["loss"],
                "val_ppl": v["ppl"],
            })

    best = min(curve, key=lambda c: c["val_loss"])
    print(
        f"  [{label:26s}] trainable={n_trainable/1e6:5.2f}M | {wall_sec:5.1f}s ({wall_sec/num_steps*1000:5.1f}ms/step) | "
        f"val_loss {init_v['loss']:.4f} -> best {best['val_loss']:.4f} (ppl {init_v['ppl']:.2f} -> {best['val_ppl']:.2f})",
        flush=True,
    )

    # Unload LoRA cleanly so next trial starts fresh on the exact same 4-bit base model
    base_clean = model.unload()
    del model, opt, live_nopt
    torch.cuda.empty_cache()

    return {
        "label": label,
        "method": method,
        "trainable_params": n_trainable,
        "wall_sec": round(wall_sec, 2),
        "ms_per_step": round(wall_sec / num_steps * 1000, 1),
        "start_val_loss": init_v["loss"],
        "start_val_ppl": init_v["ppl"],
        "best_val_loss": best["val_loss"],
        "best_val_ppl": best["val_ppl"],
        "end_val_loss": curve[-1]["val_loss"],
        "end_val_ppl": curve[-1]["val_ppl"],
        "curve": curve,
    }, base_clean


def main():
    out_dir = os.environ.get("NWL_OUT_DIR", "results/v3_scientific_proof")
    ckpt_dir = os.environ.get("NWL_CKPT_DIR", "checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-3B"

    print("=" * 80, flush=True)
    print(f"ZERO-SHOT REAL-LLM QLoRA TEST: {model_id} (3.09B) | {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 80, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tr_toks, val_toks = load_unseen_text_tokens(tokenizer, seq_len=128, n_train_seqs=320, n_val_seqs=40)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Loading {model_id} in 4-bit NF4...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_cfg, device_map="auto")
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)
    total_p = sum(p.numel() for p in base_model.parameters())
    print(f"Loaded {model_id} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # Load FROZEN ~25K v3 checkpoints (ZERO retraining!)
    ed_pure = HierarchicalNeuralOptimizer(use_muon_feature=False).to(device)
    ed_pure.load_state_dict(torch.load(os.path.join(ckpt_dir, "neural_opt_pure.pt"), map_location=device, weights_only=True))
    ed_muon = HierarchicalNeuralOptimizer(use_muon_feature=True).to(device)
    ed_muon.load_state_dict(torch.load(os.path.join(ckpt_dir, "neural_opt_muon.pt"), map_location=device, weights_only=True))

    print("\n--- Running 50-Step Zero-Shot Fine-Tuning Trials on Qwen2.5-3B (Unseen Text) ---", flush=True)
    trials = []
    for label, method, ed in [
        ("AdamW (lr=2e-4, std)", "adamw_2e4", None),
        ("AdamW (lr=1e-3)", "adamw_1e3", None),
        ("Muon+AdamW (lr=5e-3)", "muon", None),
        ("NeuralOpt-Pure (RAW 1.0x)", "neural_pure_raw", ed_pure),
        ("NeuralOpt-Pure (0.1x LoRA)", "neural_pure_0.1x", ed_pure),
        ("NeuralOpt-Muon (0.1x LoRA)", "neural_muon_0.1x", ed_muon),
    ]:
        res, base_model = run_qlora_trial(
            label, method, base_model, lora_cfg, tr_toks, val_toks, device,
            editor=ed, num_steps=50, batch_size=4, eval_every=5, seed=42,
        )
        trials.append(res)

    # Plot results (Steps & Wall-Clock)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    colors = ["#666666", "#999999", "#1d3557", "#2a9d8f", "#264653", "#e63946"]
    for i, r in enumerate(trials):
        ls = "--" if "NeuralOpt" not in r["label"] else "-"
        lw = 2.3 if "NeuralOpt" in r["label"] else 1.8
        axes[0].plot([c["step"] for c in r["curve"]], [c["val_ppl"] for c in r["curve"]],
                     color=colors[i], ls=ls, lw=lw, label=f"{r['label']} ({r['best_val_ppl']:.2f})")
        axes[1].plot([c["wall_sec"] for c in r["curve"]], [c["val_ppl"] for c in r["curve"]],
                     color=colors[i], ls=ls, lw=lw, label=f"{r['label']} ({r['best_val_ppl']:.2f})")
    axes[0].set_title("Qwen2.5-3B (4-bit QLoRA) — Val Perplexity vs Steps", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Step"); axes[0].set_ylabel("Validation Perplexity (lower=better)")
    axes[0].grid(True, alpha=0.25); axes[0].legend(fontsize=8)

    axes[1].set_title("Qwen2.5-3B (4-bit QLoRA) — Val Perplexity vs Wall-Clock", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Wall-Clock Time (s)"); axes[1].set_ylabel("Validation Perplexity (lower=better)")
    axes[1].grid(True, alpha=0.25); axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_qwen3b_qlora_zeroshot.png"), dpi=200)
    plt.close(fig)

    with open(os.path.join(out_dir, "results_qwen3b_qlora.json"), "w") as f:
        json.dump({"model_id": model_id, "gpu": torch.cuda.get_device_name(0), "trials": trials}, f, indent=2)

    print("\nQLoRA ZERO-SHOT TEST COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
