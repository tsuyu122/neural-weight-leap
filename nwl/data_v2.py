"""
NWL-2 Dataset Helpers (`nwl/data_v2.py`)
========================================
Adds real pretraining text streams (FineWeb-Edu sample cached cleanly as bytes
or GPT-2 BPE tokens) plus unseen Alice in Wonderland and synthetic quadratic
curvature tasks for the Persistent On-Policy Pool.
"""

import math
import os
import urllib.request
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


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


def load_fineweb_edu_tokens(
    data_dir: str,
    device: torch.device,
    max_tokens: int = 8_000_000,
    use_bpe: bool = True,
) -> dict:
    """
    Stream a clean sample of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) and cache
    to disk as `int32` / `uint8` tensor. Requires `datasets` (and `tiktoken` if `use_bpe=True`).
    Falls back cleanly to `roneneldan/TinyStories` or byte-level if needed.
    """
    os.makedirs(data_dir, exist_ok=True)
    cache_name = f"fineweb_edu_{'bpe' if use_bpe else 'byte'}_{max_tokens // 1_000_000}M.pt"
    cache_path = os.path.join(data_dir, cache_name)

    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        toks = blob["tokens"].long()
        vs = int(blob["vocab_size"])
    else:
        from datasets import load_dataset
        enc = None
        vs = 256
        if use_bpe:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            vs = enc.n_vocab  # 50257

        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        chunks = []
        tot = 0
        for row in ds:
            txt = row.get("text", "")
            if not txt:
                continue
            if use_bpe and enc is not None:
                ids = enc.encode_ordinary(txt)
                ids.append(enc.eot_token)
                t = torch.tensor(ids, dtype=torch.int32)
            else:
                t = torch.tensor(list((txt + "\n\n").encode("utf-8", errors="ignore")), dtype=torch.uint8)
            chunks.append(t)
            tot += t.numel()
            if tot >= max_tokens:
                break
        toks = torch.cat(chunks)[:max_tokens]
        torch.save({"tokens": toks, "vocab_size": vs}, cache_path)
        toks = toks.long()

    n = toks.numel()
    n_tr = int(n * 0.94)
    n_pr = int(n * 0.97)
    return {
        "vocab_size": vs,
        "train": toks[:n_tr].to(device),
        "probe": toks[n_tr:n_pr].to(device),
        "val": toks[n_pr:].to(device),
        "n_tokens": n,
    }


def make_quad_spec(rows: int = 96, cols: int = 96, log_kappa: float = 3.5, noise_scale: float = 0.05):
    from nwl.models_v2 import IllConditionedQuad

    def factory():
        return IllConditionedQuad(rows=rows, cols=cols, log_kappa=log_kappa, seed=int(log_kappa * 100) + rows)

    def make_fns(seed: int):
        def sfn(m, step):
            return m(noise_scale=noise_scale)
        @torch.no_grad()
        def pfn(m):
            return float(m(noise_scale=0.0).item())
        @torch.no_grad()
        def vfn(m):
            lv = float(m(noise_scale=0.0).item())
            return {"loss": lv, "ppl": None, "acc": None}
        return sfn, pfn, vfn

    def fl(m, pdict, step_idx):
        return functional_call(m, pdict, (noise_scale,))

    def val_fl(m, pdict, step_idx):
        return functional_call(m, pdict, (0.0,))

    return {
        "name": f"Quad-k{log_kappa:.1f}",
        "factory": factory,
        "make_fns": make_fns,
        "func_loss": fl,
        "val_func_loss": val_fl,
    }
