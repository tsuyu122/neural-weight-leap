"""Small multi-architecture proxy tasks shared by the meta-training scripts."""
from typing import List
import torch
import torch.nn.functional as F
from torch.func import functional_call
from nwl.datasets import (
    make_ae_fns,
    make_cls_fns,
    make_lm_fns,
)
from nwl.models import (
    CompactCNN,
    ConvAutoencoder,
)
from nwl.models_v4 import (
    DenseGQATransformer,
    HybridO1MoDTransformer,
    LoRAAdaptedLM,
    SparseMoETransformer,
)


def make_ae_3tuple(ds, batch_size, device, seed):
    sfn, pfn = make_ae_fns(ds, batch_size, device, seed)
    return sfn, pfn, lambda m: {"loss": pfn(m)}


def build_proxy_soup(fmnist, shkspr, device: torch.device) -> List[dict]:
    """Build 6-task multi-architecture proxy soup (all 171K–1.3M trainable params!)."""
    vs = shkspr["vocab_size"]
    seq_len = 64

    def make_lm_func_loss(seed_off: int, bs: int = 16, split: str = "train"):
        tok_src = shkspr[split]
        n_src = tok_src.size(0)
        rng = torch.Generator(device=device).manual_seed(seed_off)
        def fl(model, pdict, step_idx):
            starts = torch.randint(0, n_src - seq_len - 1, (bs,), generator=rng, device=device)
            idx = starts.unsqueeze(1) + torch.arange(seq_len + 1, device=device).unsqueeze(0)
            toks = tok_src[idx]
            logits = functional_call(model, pdict, (toks[:, :-1],))
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), toks[:, 1:].reshape(-1))
        return fl

    def make_cls_func_loss(ds, seed_off: int, bs: int = 64, split: str = "train"):
        X_src = ds["train_X"] if split == "train" else ds["probe_X"]
        y_src = ds["train_y"] if split == "train" else ds["probe_y"]
        rng = torch.Generator(device=device).manual_seed(seed_off)
        n_src = X_src.size(0)
        def fl(model, pdict, step_idx):
            idx = torch.randint(0, n_src, (bs,), generator=rng, device=device)
            xb, yb = X_src[idx], y_src[idx]
            logits = functional_call(model, pdict, (xb,))
            return F.cross_entropy(logits, yb)
        return fl

    def make_ae_func_loss(ds, seed_off: int, bs: int = 64, split: str = "train"):
        X_src = ds["train_X"] if split == "train" else ds["probe_X"]
        rng = torch.Generator(device=device).manual_seed(seed_off)
        n_src = X_src.size(0)
        def fl(model, pdict, step_idx):
            idx = torch.randint(0, n_src, (bs,), generator=rng, device=device)
            clean = X_src[idx]
            noisy = clean + 0.25 * torch.randn_like(clean)
            recon = functional_call(model, pdict, (noisy,))
            return F.mse_loss(recon, clean)
        return fl

    return [
        {
            "name": "DenseGQA",
            "factory": lambda: DenseGQATransformer(vocab_size=vs, d=128, n_layers=3, n_heads=4, n_kv_heads=2, max_seq=128),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(11, split="train"),
            "val_func_loss": make_lm_func_loss(111, split="probe"),
        },
        {
            "name": "HybridO1MoD",
            "factory": lambda: HybridO1MoDTransformer(vocab_size=vs, d=128, n_layers=3, n_heads=4, max_seq=128),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(22, split="train"),
            "val_func_loss": make_lm_func_loss(122, split="probe"),
        },
        {
            "name": "SparseMoE",
            "factory": lambda: SparseMoETransformer(vocab_size=vs, d=96, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=6, expert_hidden=64, max_seq=128),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(33, split="train"),
            "val_func_loss": make_lm_func_loss(133, split="probe"),
        },
        {
            "name": "LoRA-LM",
            "factory": lambda: LoRAAdaptedLM(vocab_size=vs, d=128, n_layers=3, r=16),
            "make_fns": lambda s: make_lm_fns(shkspr, 16, 64, device, s),
            "func_loss": make_lm_func_loss(44, split="train"),
            "val_func_loss": make_lm_func_loss(144, split="probe"),
        },
        {
            "name": "CompactCNN",
            "factory": lambda: CompactCNN(num_classes=10),
            "make_fns": lambda s: make_cls_fns(fmnist, 64, device, s),
            "func_loss": make_cls_func_loss(fmnist, 55, split="train"),
            "val_func_loss": make_cls_func_loss(fmnist, 155, split="probe"),
        },
        {
            "name": "ConvAE-MSE",
            "factory": lambda: ConvAutoencoder(),
            "make_fns": lambda s: make_ae_3tuple(fmnist, 64, device, s),
            "func_loss": make_ae_func_loss(fmnist, 66, split="train"),
            "val_func_loss": make_ae_func_loss(fmnist, 166, split="probe"),
        },
    ]
