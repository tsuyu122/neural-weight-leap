"""
Shared dataset loaders and task batch/probe/val builders (FashionMNIST, CIFAR-10, TinyShakespeare).
Preloads compact datasets onto GPU VRAM for accurate wall-clock benchmarking.
"""

import math
import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms


def load_fashion_mnist(data_dir: str, device: torch.device):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    tr = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tfm)
    te = datasets.FashionMNIST(data_dir, train=False, download=True, transform=tfm)
    X_tr = torch.stack([tr[i][0] for i in range(len(tr))])
    y_tr = torch.tensor([tr[i][1] for i in range(len(tr))], dtype=torch.long)
    X_te = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y_te = torch.tensor([te[i][1] for i in range(len(te))], dtype=torch.long).to(device)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(X_tr), generator=g)
    return {
        "train_X": X_tr[perm[1024:]].to(device),
        "train_y": y_tr[perm[1024:]].to(device),
        "probe_X": X_tr[perm[:512]].to(device),
        "probe_y": y_tr[perm[:512]].to(device),
        "val_X": X_te,
        "val_y": y_te,
    }


def load_cifar10(data_dir: str, device: torch.device):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    tr = datasets.CIFAR10(data_dir, train=True, download=True, transform=tfm)
    te = datasets.CIFAR10(data_dir, train=False, download=True, transform=tfm)
    X_tr = torch.stack([tr[i][0] for i in range(len(tr))])
    y_tr = torch.tensor([tr[i][1] for i in range(len(tr))], dtype=torch.long)
    X_te = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y_te = torch.tensor([te[i][1] for i in range(len(te))], dtype=torch.long).to(device)
    g = torch.Generator().manual_seed(1)
    perm = torch.randperm(len(X_tr), generator=g)
    return {
        "train_X": X_tr[perm[1024:]].to(device),
        "train_y": y_tr[perm[1024:]].to(device),
        "probe_X": X_tr[perm[:256]].to(device),
        "probe_y": y_tr[perm[:256]].to(device),
        "val_X": X_te[:4096],
        "val_y": y_te[:4096],
    }


def load_tiny_shakespeare(data_dir: str, device: torch.device):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "tinyshakespeare.txt")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        raw = f.read()
    data = torch.tensor(list(raw), dtype=torch.long, device=device)
    n = len(data)
    n_train = int(n * 0.90)
    n_probe = int(n * 0.94)
    return {
        "train": data[:n_train],
        "probe": data[n_train:n_probe],
        "val": data[n_probe:],
        "vocab_size": 256,
    }


def make_cls_fns(ds: dict, batch_size: int, device: torch.device, seed: int, augment_flip: bool = False):
    rng = torch.Generator(device=device).manual_seed(seed + 1000)
    n_tr = ds["train_X"].shape[0]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng, device=device)
        xb, yb = ds["train_X"][idx], ds["train_y"][idx]
        if augment_flip:
            flip_mask = torch.rand(xb.size(0), device=device) < 0.5
            xb = torch.where(flip_mask.view(-1, 1, 1, 1), xb.flip(-1), xb)
        return F.cross_entropy(model(xb), yb)

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(ds["probe_X"])
        return float(F.cross_entropy(logits.float(), ds["probe_y"]).item())

    @torch.no_grad()
    def val_fn(model: nn.Module) -> dict:
        model.eval()
        X, y = ds["val_X"], ds["val_y"]
        total_loss, total_corr = 0.0, 0
        for i in range(0, X.size(0), 512):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(X[i:i + 512])
            total_loss += float(F.cross_entropy(logits.float(), y[i:i + 512], reduction="sum").item())
            total_corr += int((logits.argmax(dim=1) == y[i:i + 512]).sum().item())
        loss = total_loss / X.size(0)
        return {"loss": loss, "ppl": math.exp(min(loss, 20.0)), "acc": total_corr / X.size(0)}

    return step_fn, probe_fn, val_fn


def make_ae_fns(ds: dict, batch_size: int, device: torch.device, seed: int):
    rng = torch.Generator(device=device).manual_seed(seed + 2000)
    n_tr = ds["train_X"].shape[0]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")
    g_p = torch.Generator(device=device).manual_seed(42)
    probe_noisy = ds["probe_X"] + 0.35 * torch.randn(ds["probe_X"].shape, generator=g_p, device=device)

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng, device=device)
        clean = ds["train_X"][idx]
        noisy = clean + 0.35 * torch.randn_like(clean)
        return F.mse_loss(model(noisy), clean)

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(probe_noisy)
        return float(F.mse_loss(out.float(), ds["probe_X"]).item())

    return step_fn, probe_fn


def make_lm_fns(lm_ds: dict, batch_size: int, seq_len: int, device: torch.device, seed: int):
    rng = torch.Generator(device=device).manual_seed(seed + 3000)
    tr, pr, va = lm_ds["train"], lm_ds["probe"], lm_ds["val"]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = (device.type == "cuda")

    def build_fixed_batches(toks: torch.Tensor, n_seqs: int):
        stride = max(1, (len(toks) - seq_len - 1) // n_seqs)
        starts = [i * stride for i in range(n_seqs)]
        x = torch.stack([toks[s:s + seq_len] for s in starts])
        y = torch.stack([toks[s + 1:s + 1 + seq_len] for s in starts])
        return x, y

    probe_x, probe_y = build_fixed_batches(pr, 32)
    val_x, val_y = build_fixed_batches(va, 96)

    def step_fn(model: nn.Module, step: int) -> torch.Tensor:
        starts = torch.randint(0, len(tr) - seq_len - 1, (batch_size,), generator=rng, device=device)
        offsets = torch.arange(seq_len + 1, device=device).unsqueeze(0)
        chunk = tr[starts.unsqueeze(1) + offsets]
        logits = model(chunk[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1))

    @torch.no_grad()
    def probe_fn(model: nn.Module) -> float:
        model.eval()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(probe_x)
        return float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), probe_y.reshape(-1)).item())

    @torch.no_grad()
    def val_fn(model: nn.Module) -> dict:
        model.eval()
        total_loss, n_chunks = 0.0, 0
        for i in range(0, val_x.size(0), 32):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(val_x[i:i + 32])
            total_loss += float(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), val_y[i:i + 32].reshape(-1)).item())
            n_chunks += 1
        loss = total_loss / n_chunks
        return {"loss": loss, "ppl": math.exp(min(loss, 20.0)), "acc": None}

    return step_fn, probe_fn, val_fn
