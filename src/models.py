"""
Multi-Task & Scaled Architectures (Pure Weight-Parameterized: NO BatchNorm buffers!)

Phase 1 (Small Multi-Task Training Suite):
  1. CompactCNN        (~207k params) — FashionMNIST classification (Cross-Entropy + PPL)
  2. ConvAutoencoder   (~171k params) — FashionMNIST denoising autoencoder (MSE loss)
  3. YOCOLanguageModel (~804k params) — TinyShakespeare char LM (Self-Decoder + Cross-Decoder, CE + PPL)

Phase 3/4 (Scaled & Unseen Zero-Shot Generalization Suite):
  4. WideCNN           (~1.52M params) — Scaled FashionMNIST classifier (7x larger than CompactCNN)
  5. ResNetTiny        (~4.02M params) — Unseen CIFAR-10 classifier (19x larger, GroupNorm ResNet)
  6. YOCOLanguageModel (~13.55M params) — Scaled YOCO-Medium LM (17x larger modern decoder-decoder)
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# 1. Vision Classifiers (CompactCNN ~207k & WideCNN ~1.5M)
# ==============================================================================

class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, 32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, 64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.gn3 = nn.GroupNorm(8, 64)
        self.fc1 = nn.Linear(64 * 3 * 3, 256)
        self.ln1 = nn.LayerNorm(256)
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.gn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = F.gelu(self.gn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = F.gelu(self.gn3(self.conv3(x)))
        x = F.adaptive_avg_pool2d(x, 3).flatten(1)
        x = F.gelu(self.ln1(self.fc1(x)))
        return self.head(x)


class WideCNN(nn.Module):
    """~1.5M param scaled classifier for FashionMNIST."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, 64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, 128)
        self.conv3 = nn.Conv2d(128, 192, 3, padding=1)
        self.gn3 = nn.GroupNorm(16, 192)
        self.conv4 = nn.Conv2d(192, 192, 3, padding=1)
        self.gn4 = nn.GroupNorm(16, 192)
        self.fc1 = nn.Linear(192 * 3 * 3, 512)
        self.ln1 = nn.LayerNorm(512)
        self.head = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.gn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = F.gelu(self.gn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = F.gelu(self.gn3(self.conv3(x)))
        x = F.gelu(self.gn4(self.conv4(x)))
        x = F.adaptive_avg_pool2d(x, 3).flatten(1)
        x = F.gelu(self.ln1(self.fc1(x)))
        return self.head(x)


# ==============================================================================
# 2. Denoising ConvAutoencoder (~250k params — MSE Regression Objective!)
# ==============================================================================

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(1, 32, 3, stride=2, padding=1)   # 14x14
        self.egn1 = nn.GroupNorm(8, 32)
        self.enc2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)  # 7x7
        self.egn2 = nn.GroupNorm(8, 64)
        self.mid1 = nn.Conv2d(64, 96, 3, padding=1)
        self.mgn1 = nn.GroupNorm(8, 96)
        self.mid2 = nn.Conv2d(96, 64, 3, padding=1)
        self.mgn2 = nn.GroupNorm(8, 64)
        self.dec1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)  # 14x14
        self.dgn1 = nn.GroupNorm(8, 32)
        self.dec2 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)  # 28x28
        self.dgn2 = nn.GroupNorm(4, 16)
        self.head = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.egn1(self.enc1(x)))
        h = F.gelu(self.egn2(self.enc2(h)))
        h = F.gelu(self.mgn1(self.mid1(h)))
        h = F.gelu(self.mgn2(self.mid2(h)))
        h = F.gelu(self.dgn1(self.dec1(h)))
        h = F.gelu(self.dgn2(self.dec2(h)))
        return self.head(h)


# ==============================================================================
# 3. Scaled Unseen Vision Model: ResNetTiny (~4.02M params for CIFAR-10)
# ==============================================================================

class GNResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(16, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(16, out_ch), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class ResNetTiny(nn.Module):
    """~2.8M param GroupNorm ResNet for CIFAR-10 (3x32x32, 10 classes)."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.stem_gn = nn.GroupNorm(8, 64)
        self.layer1 = nn.Sequential(GNResBlock(64, 64, 1), GNResBlock(64, 64, 1))
        self.layer2 = nn.Sequential(GNResBlock(64, 128, 2), GNResBlock(128, 128, 1))
        self.layer3 = nn.Sequential(GNResBlock(128, 256, 2), GNResBlock(256, 256, 1))
        self.layer4 = nn.Sequential(GNResBlock(256, 256, 2))
        self.head_ln = nn.LayerNorm(256)
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.stem_gn(self.stem(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.mean(dim=(2, 3))
        return self.head(self.head_ln(x))


class ResNetProxy(nn.Module):
    """~440K param GroupNorm ResNet proxy for FashionMNIST (1x28x28, 10 classes)."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Conv2d(1, 32, 3, padding=1, bias=False)
        self.stem_gn = nn.GroupNorm(8, 32)
        self.layer1 = nn.Sequential(GNResBlock(32, 32, 1), GNResBlock(32, 32, 1))
        self.layer2 = nn.Sequential(GNResBlock(32, 64, 2), GNResBlock(64, 64, 1))
        self.layer3 = nn.Sequential(GNResBlock(64, 96, 2))
        self.head_ln = nn.LayerNorm(96)
        self.head = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.stem_gn(self.stem(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.mean(dim=(2, 3))
        return self.head(self.head_ln(x))


# ==============================================================================
# 4. YOCO (You Only Cache Once) Decoder-Decoder Language Model
#    Self-Decoder (Sliding-Window Causal Attention) -> Single Shared KV Cache
#    -> Cross-Decoder (Global Causal Cross-Attention reusing shared K, V)
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class YOCOSelfDecoderBlock(nn.Module):
    """Self-decoder block with causal sliding-window attention + SwiGLU."""
    def __init__(self, dim: int, n_heads: int, window_size: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window_size = window_size
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * 8 / 3 // 32 * 32) or dim * 2)

    def forward(self, x: torch.Tensor, swa_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=swa_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class YOCOCrossDecoderBlock(nn.Module):
    """Cross-decoder block: computes ONLY Q and reuses the single shared global (K, V) cache."""
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * 8 / 3 // 32 * 32) or dim * 2)

    def forward(self, x: torch.Tensor, k_shared: torch.Tensor, v_shared: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(self.norm1(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k_shared, v_shared, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class YOCOLanguageModel(nn.Module):
    """
    Compact & Scalable YOCO (You Only Cache Once) LM:
      - Mini-YOCO:   dim=128, n_self=2, n_cross=2, n_heads=4 (~804k params)
      - YOCO-Medium: dim=384, n_self=4, n_cross=4, n_heads=6 (~13.55M params)
    """
    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 128,
        n_self: int = 2,
        n_cross: int = 2,
        n_heads: int = 4,
        max_seq_len: int = 256,
        window_size: int = 64,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window_size = window_size

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)

        self.self_blocks = nn.ModuleList([
            YOCOSelfDecoderBlock(dim, n_heads, window_size=window_size) for _ in range(n_self)
        ])
        # Single global KV cache producer (YOCO core!)
        self.kv_norm = RMSNorm(dim)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)

        self.cross_blocks = nn.ModuleList([
            YOCOCrossDecoderBlock(dim, n_heads) for _ in range(n_cross)
        ])
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # Precompute sliding-window causal mask buffer (pure constant, not a learned stat)
        idx = torch.arange(max_seq_len)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        swa = (diff >= 0) & (diff < window_size)
        self.register_buffer("swa_mask_full", swa, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        swa_mask = self.swa_mask_full[:T, :T]
        for blk in self.self_blocks:
            x = blk(x, swa_mask)
        # Produce single global KV cache once
        kv = self.kv_proj(self.kv_norm(x))
        k_s, v_s = kv.chunk(2, dim=-1)
        k_s = k_s.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v_s = v_s.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        for blk in self.cross_blocks:
            x = blk(x, k_s, v_s)
        return self.lm_head(self.final_norm(x))


# ==============================================================================
# 5. Scaled Unseen-Objective Model: WideConvAutoencoder (~1.0M params, CIFAR-10 RGB MSE)
# ==============================================================================

class WideConvAutoencoder(nn.Module):
    """
    ~1.0M param RGB denoising autoencoder for CIFAR-10 (3x32x32).
    Tests zero-shot transfer to BOTH an unseen dataset (CIFAR-10) AND an unseen
    regression objective (MSE denoising) at ~6x larger scale than ConvAutoencoder.
    """
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(3, 64, 3, stride=2, padding=1)    # 16x16
        self.egn1 = nn.GroupNorm(8, 64)
        self.enc2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)  # 8x8
        self.egn2 = nn.GroupNorm(16, 128)
        self.mid1 = nn.Conv2d(128, 192, 3, padding=1)
        self.mgn1 = nn.GroupNorm(16, 192)
        self.mid2 = nn.Conv2d(192, 192, 3, padding=1)
        self.mgn2 = nn.GroupNorm(16, 192)
        self.mid3 = nn.Conv2d(192, 128, 3, padding=1)
        self.mgn3 = nn.GroupNorm(16, 128)
        self.dec1 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)  # 16x16
        self.dgn1 = nn.GroupNorm(8, 64)
        self.dec2 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)   # 32x32
        self.dgn2 = nn.GroupNorm(8, 32)
        self.head = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.egn1(self.enc1(x)))
        h = F.gelu(self.egn2(self.enc2(h)))
        h = F.gelu(self.mgn1(self.mid1(h)))
        h = F.gelu(self.mgn2(self.mid2(h)))
        h = F.gelu(self.mgn3(self.mid3(h)))
        h = F.gelu(self.dgn1(self.dec1(h)))
        h = F.gelu(self.dgn2(self.dec2(h)))
        return self.head(h)


def build_yoco_large_probe() -> YOCOLanguageModel:
    """~44.88M param YOCO-Large model used for Phase 4 scaling curve measurements."""
    return YOCOLanguageModel(
        vocab_size=256, dim=576, n_self=6, n_cross=6, n_heads=9,
        max_seq_len=192, window_size=64,
    )
