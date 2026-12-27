"""
NWL-2 Second-Generation Architectures (`src/models_v2.py`)
==========================================================
Pure weight-parameterized (no BatchNorm) modern architectures for NWL-2
meta-training, generalization benchmarks, and long-horizon validation:
  1. LlamaMini / Llama-35M — RoPE + SwiGLU + RMSNorm + SDPA causal decoder LM
  2. ViTTiny               — Patch-4 Vision Transformer (RMSNorm + SwiGLU + SDPA)
  3. IllConditionedQuad    — Synthetic ill-conditioned quadratic task (kappa 1e2..1e5)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models_v4 import RMSNorm, SwiGLU


# ==============================================================================
# 1. Rotary Position Embedding (RoPE) + Llama Decoder LM
# ==============================================================================

def _build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None, dtype=torch.float32):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cos(freqs).to(dtype)
    sin = torch.sin(freqs).to(dtype)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class LlamaRoPEAttention(nn.Module):
    def __init__(self, d: int, n_heads: int = 8, n_kv_heads: Optional[int] = None, max_seq: int = 512):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert d % n_heads == 0 and n_heads % self.n_kv_heads == 0
        self.head_dim = d // n_heads
        assert self.head_dim % 2 == 0
        self.kv_repeat = n_heads // self.n_kv_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        cos, sin = _build_rope_cache(max_seq, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, self.rope_cos, self.rope_sin)
        k = _apply_rope(k, self.rope_cos, self.rope_sin)
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, C))


class LlamaBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv_heads: Optional[int] = None,
                 mlp_hidden: Optional[int] = None, max_seq: int = 512):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = LlamaRoPEAttention(d, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq=max_seq)
        self.n2 = RMSNorm(d)
        if mlp_hidden is None:
            mlp_hidden = int(round(d * 8.0 / 3.0 / 32.0)) * 32
        self.mlp = SwiGLU(d, max(64, mlp_hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class LlamaLM(nn.Module):
    """RoPE + SwiGLU + RMSNorm causal language model (no BatchNorm, tied head optional)."""
    def __init__(
        self,
        vocab_size: int = 256,
        d: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        n_kv_heads: Optional[int] = None,
        mlp_hidden: Optional[int] = None,
        max_seq: int = 512,
        tie_weights: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList([
            LlamaBlock(d, n_heads=n_heads, n_kv_heads=n_kv_heads, mlp_hidden=mlp_hidden, max_seq=max_seq)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        for name, p in self.named_parameters():
            if p.ndim >= 2:
                std = 0.02 / math.sqrt(2.0 * n_layers) if (name.endswith("wo.weight") or name.endswith("w3.weight")) else 0.02
                nn.init.normal_(p, mean=0.0, std=std)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))


def build_llama_proxy(vocab_size: int = 256) -> LlamaLM:
    """Small Llama proxy (~0.88M params) for fast persistent-pool meta-training."""
    return LlamaLM(vocab_size=vocab_size, d=128, n_layers=4, n_heads=4, n_kv_heads=2, max_seq=256)


def build_llama_medium(vocab_size: int = 256) -> LlamaLM:
    """Medium Llama (~13.1M params) for unseen evaluation."""
    return LlamaLM(vocab_size=vocab_size, d=384, n_layers=8, n_heads=6, n_kv_heads=2, max_seq=256)


def build_llama_35m(vocab_size: int = 50257) -> LlamaLM:
    """~35M-44M Llama for long-horizon FineWeb-Edu validation on L4 (d=512, 8 layers, tied head)."""
    # With GPT-2 vocab 50257, d=512 tied = 25.7M emb + 8 * 3.15M blocks ~ 50.9M; d=384 tied = 19.3M + 14.2M ~ 33.5M!
    if vocab_size > 10000:
        return LlamaLM(
            vocab_size=vocab_size, d=384, n_layers=8, n_heads=6, n_kv_heads=2,
            mlp_hidden=1024, max_seq=512, tie_weights=True,
        )
    return LlamaLM(
        vocab_size=vocab_size, d=512, n_layers=10, n_heads=8, n_kv_heads=4,
        mlp_hidden=1408, max_seq=512, tie_weights=False,
    )


# ==============================================================================
# 2. Vision Transformer (ViT-Tiny, pure weight-parameterized, no BatchNorm)
# ==============================================================================

class ViTBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, mlp_mult: float = 2.5):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.mlp = SwiGLU(d, int(d * mlp_mult))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, N, C))
        x = x + self.mlp(self.n2(x))
        return x


class ViTTiny(nn.Module):
    """Compact Vision Transformer for 28x28 (FashionMNIST) or 32x32 (CIFAR-10)."""
    def __init__(
        self,
        in_ch: int = 3,
        img_size: int = 32,
        patch_size: int = 4,
        d: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        num_classes: int = 10,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_ch, d, kernel_size=patch_size, stride=patch_size)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches + 1, d) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(d, n_heads=n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_tok.expand(B, -1, -1)
        x = torch.cat([cls, p], dim=1) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x[:, 0]))


def build_vit_proxy() -> ViTTiny:
    """Small FashionMNIST ViT proxy (~0.45M params)."""
    return ViTTiny(in_ch=1, img_size=28, patch_size=4, d=96, n_layers=4, n_heads=4, num_classes=10)


def build_vit_cifar() -> ViTTiny:
    """Unseen CIFAR-10 ViT-Tiny target (~2.9M params)."""
    return ViTTiny(in_ch=3, img_size=32, patch_size=4, d=192, n_layers=6, n_heads=6, num_classes=10)


# ==============================================================================
# 3. Synthetic Ill-Conditioned Quadratic / Curvature Probe
# ==============================================================================

class IllConditionedQuad(nn.Module):
    """
    Pure ill-conditioned least-squares matrix problem:
      L(W) = 0.5 * mean(((W - W_star) * diag_scales)^2) + 0.01 * mean((W @ Q)^2)
    Condition numbers span kappa in [1e2, 1e5], teaching pure curvature adaptation!
    """
    def __init__(self, rows: int = 128, cols: int = 128, log_kappa: float = 3.5, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(rows, cols, generator=g) * 0.5)
        self.bias = nn.Parameter(torch.randn(rows, generator=g) * 0.2)
        self.register_buffer("W_star", torch.randn(rows, cols, generator=g) * 0.3)
        self.register_buffer("b_star", torch.randn(rows, generator=g) * 0.1)
        # Log-spaced eigenvalue scaling along rows & cols
        sr = torch.logspace(-log_kappa * 0.25, log_kappa * 0.25, rows)
        sc = torch.logspace(-log_kappa * 0.25, log_kappa * 0.25, cols)
        self.register_buffer("scale_mat", sr.unsqueeze(1) * sc.unsqueeze(0))
        self.register_buffer("scale_vec", sr)

    def forward(self, noise_scale: float = 0.0) -> torch.Tensor:
        diff_w = (self.W - self.W_star) * self.scale_mat
        diff_b = (self.bias - self.b_star) * self.scale_vec
        if noise_scale > 0.0:
            diff_w = diff_w + noise_scale * torch.randn_like(diff_w)
        # Normalize so initial loss is O(1) while relative Hessian conditioning stays kappa!
        norm_c = float(self.scale_mat.pow(2).mean().item()) + 1e-6
        return (0.5 * diff_w.pow(2).mean() + 0.1 * diff_b.pow(2).mean()) / norm_c
