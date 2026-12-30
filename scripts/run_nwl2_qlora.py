"""
NWL-2 Zero-Shot Qwen2.5-3B 4-bit QLoRA Benchmark (`raw 1.0x`)
=============================================================
Compares on identical GPU, seed, and unseen corpus (*Alice in Wonderland*):
  - AdamW (lr=2e-4, standard)
  - NorMuon (LoRA-safe, muon_lr=0.005, adam_lr=5e-4)
  - NWL-2 + R6 (RAW 1.0x, zero lr_mult tuning!)
"""

import argparse
import json
import math
import os
import time
import urllib.request

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nwl.nwl2 import NWL2, load_nwl2_checkpoint
from nwl.spectral import build_normuon_optimizer
from nwl25_common import build_normuon_ema


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/nwl2-1m.safetensors")
    parser.add_argument("--out", default="results/nwl2/nwl2_qwen3b_qlora.json")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--data-dir", default=os.environ.get("NWL_DATA_DIR", "data"))
    parser.add_argument("--methods", default="adamw,normuon,nwl2_raw_1x")
    args = parser.parse_args()

    device = torch.device("cuda")
    os.makedirs(args.data_dir, exist_ok=True)
    alice_path = os.path.join(args.data_dir, "alice_unseen.txt")
    if not os.path.exists(alice_path):
        urllib.request.urlretrieve("https://www.gutenberg.org/files/11/11-0.txt", alice_path)
    with open(alice_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    model_id = "Qwen/Qwen2.5-3B"
    tok = AutoTokenizer.from_pretrained(model_id)
    ids_t = torch.tensor(tok.encode(text), dtype=torch.long)
    n_tr = int(len(ids_t) * 0.85)
    tr_ids, va_ids = ids_t[:n_tr], ids_t[n_tr:]
    seq_len = 128

    def get_batch(src, seed_i, bs=4):
        g = torch.Generator().manual_seed(seed_i)
        starts = torch.randint(0, len(src) - seq_len - 1, (bs,), generator=g)
        return torch.stack([src[s:s + seq_len] for s in starts]).to(device)

    @torch.no_grad()
    def eval_val(m):
        m.eval()
        tot = 0.0
        for i in range(10):
            xb = get_batch(va_ids, 9000 + i, bs=4)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tot += float(m(input_ids=xb, labels=xb).loss.item())
        lv = tot / 10.0
        return round(lv, 4), round(math.exp(min(lv, 20.0)), 2)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    results = {"gpu": torch.cuda.get_device_name(0), "ckpt": args.ckpt, "steps": args.steps, "results": {}}
    for method in methods:
        print(f"\n--- Qwen2.5-3B QLoRA: {method} ---", flush=True)
        torch.manual_seed(42)
        base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_cfg, device_map={"": 0})
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        m = get_peft_model(base, lora_cfg)
        for p in m.parameters():
            if p.requires_grad:
                p.data = p.data.float()

        if method == "adamw":
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
        elif method == "adamw_cos":
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
        elif method == "normuon":
            opt = build_normuon_optimizer(m, muon_lr=0.005, adam_lr=5e-4, wd=1e-4, ns_steps=5)
        elif method == "normuon_ema":
            opt = build_normuon_ema(m, muon_lr=0.005, adam_lr=5e-4, wd=1e-4, adam_beta2=0.99)
        elif method == "nwl2_raw_1x":
            ed = load_nwl2_checkpoint(args.ckpt, device)
            opt = NWL2(m, editor=ed, lr_mult=1.0, total_steps=args.steps, ns_steps=5)
        elif method == "nwl2_no_horizon":
            ed = load_nwl2_checkpoint(args.ckpt, device)
            opt = NWL2(m, editor=ed, lr_mult=1.0, total_steps=None, ns_steps=5)
        elif method == "nwl2_0.5x":
            ed = load_nwl2_checkpoint(args.ckpt, device)
            opt = NWL2(m, editor=ed, lr_mult=0.5, total_steps=args.steps, ns_steps=5)
        else:
            raise ValueError(method)

        l0, p0 = eval_val(m)
        curve = [{"step": 0, "loss": l0, "ppl": p0}]
        print(f"  step  0 | val_loss={l0:.4f} | ppl={p0:.2f}", flush=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for st in range(1, args.steps + 1):
            if method == "adamw_cos":
                prog = min(float(st) / float(max(args.steps, 1)), 1.0)
                lr_cur = 2e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
            m.train()
            opt.zero_grad(set_to_none=True)
            xb = get_batch(tr_ids, 1000 + st, bs=4)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = m(input_ids=xb, labels=xb).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            if method.startswith("nwl2"):
                opt.step(loss=loss)
            else:
                opt.step()
            if st in (10, 20, 40, 60, args.steps):
                lv, pv = eval_val(m)
                curve.append({"step": st, "loss": lv, "ppl": pv})
                print(f"  step {st:2d} | val_loss={lv:.4f} | ppl={pv:.2f}", flush=True)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        results["results"][method] = {
            "start_loss": l0, "start_ppl": p0,
            "end_loss": curve[-1]["loss"], "end_ppl": curve[-1]["ppl"],
            "best_loss": min(c["loss"] for c in curve),
            "wall_sec": round(sec, 1), "ms_per_step": round(1000.0 * sec / args.steps, 1),
            "curve": curve,
        }
        del m, base, opt
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Saved {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
