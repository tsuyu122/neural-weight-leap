"""
v4 Multi-Architecture Proxy & Zero-Shot Evaluation Models
=========================================================
Pure weight-parameterized (no BatchNorm) modern architectures covering:
  1. DenseGQATransformer    — Dense LLM with GQA + SwiGLU + RMSNorm
  2. HybridO1MoDTransformer — Speed-benchmark winner: Gated-Conv1D O(1) + MLA + MoD 50%
  3. SparseMoETransformer   — Sparse MoE (Top-2 routing, per-expert tensors + router)
  4. LoRAAdaptedLM          — Frozen base LM + trainable rank-16 LoRA adapters (thin matrices!)

Both small proxy sizes (~0.8M–2.0M) for fast the first prototype-110K meta-training AND
scaled unseen sizes (~8.27M SparseMoE-Large) for zero-shot evaluation!
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class GQAAttention(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, n_kv_heads: int = 2):
        super().__init__()
        assert d % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d // n_heads
        self.kv_repeat = n_heads // n_kv_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, C))


class DenseGQABlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, n_kv_heads: int = 2, mlp_mult: float = 2.5):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = GQAAttention(d, n_heads=n_heads, n_kv_heads=n_kv_heads)
        self.n2 = RMSNorm(d)
        self.mlp = SwiGLU(d, int(d * mlp_mult))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class DenseGQATransformer(nn.Module):
    """Modern Dense LLM proxy (~1.1M params with d=160, n_layers=4)."""
    def __init__(self, vocab_size: int = 256, d: int = 160, n_layers: int = 4,
                 n_heads: int = 4, n_kv_heads: int = 2, max_seq: int = 256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([
            DenseGQABlock(d, n_heads=n_heads, n_kv_heads=n_kv_heads) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))


class GatedConv1DMixer(nn.Module):
    """Fast O(1) decode-state causal depthwise-conv gated mixer (Mamba/RWKV family)."""
    def __init__(self, d: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.dw_conv = nn.Conv1d(d, d, kernel_size=kernel_size, groups=d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_pad = F.pad(u.transpose(1, 2), (self.kernel_size - 1, 0))
        y = self.dw_conv(u_pad).transpose(1, 2)
        return self.out_proj(F.silu(gate) * y)


class MLAAttention(nn.Module):
    """Multi-Head Latent Attention (DeepSeek-V2/V3 compressed KV latent)."""
    def __init__(self, d: int, n_heads: int = 4, kv_latent_dim: int = 48):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.w_dkv = nn.Linear(d, kv_latent_dim, bias=False)
        self.w_uk = nn.Linear(kv_latent_dim, d, bias=False)
        self.w_uv = nn.Linear(kv_latent_dim, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        c_kv = self.w_dkv(x)
        k = self.w_uk(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, C))


class HybridO1MoDBlock(nn.Module):
    """Alternates O(1) Gated-Conv1D or MLA with soft-gated Mixture-of-Depths routing."""
    def __init__(self, d: int, use_mla: bool = False, n_heads: int = 4):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.mixer = MLAAttention(d, n_heads=n_heads, kv_latent_dim=max(32, d // 3)) if use_mla else GatedConv1DMixer(d)
        self.n2 = RMSNorm(d)
        self.mlp = SwiGLU(d, int(d * 2.5))
        self.mod_router = nn.Linear(d, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.sigmoid(self.mod_router(x))
        x = x + r * self.mixer(self.n1(x))
        x = x + r * self.mlp(self.n2(x))
        return x


class HybridO1MoDTransformer(nn.Module):
    """Hybrid O(1) Conv1D + MLA + MoD proxy (~1.1M params)."""
    def __init__(self, vocab_size: int = 256, d: int = 160, n_layers: int = 4,
                 n_heads: int = 4, max_seq: int = 256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([
            HybridO1MoDBlock(d, use_mla=(i % 2 == 1), n_heads=n_heads) for i in range(n_layers)
        ])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))


class SparseMoELayer(nn.Module):
    """Sparse Top-2 MoE with separate per-expert tensors (real sparse/intermittent gradients)."""
    def __init__(self, d: int, hidden: int, n_experts: int = 6, top_k: int = 2):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d, hidden) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        probs = F.softmax(self.router(flat), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-8)

        out = torch.zeros_like(flat)
        for e_id, expert in enumerate(self.experts):
            mask = (topk_idx == e_id)
            tok_mask = mask.any(dim=-1)
            if not tok_mask.any():
                continue
            sel_x = flat[tok_mask]
            sel_w = (topk_w[tok_mask] * mask[tok_mask].to(topk_w.dtype)).sum(dim=-1, keepdim=True)
            out[tok_mask] = out[tok_mask] + sel_w * expert(sel_x)
        return out.view(B, T, C)


class SparseMoEBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, n_kv_heads: int = 2,
                 n_experts: int = 6, expert_hidden: Optional[int] = None):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = GQAAttention(d, n_heads=n_heads, n_kv_heads=n_kv_heads)
        self.n2 = RMSNorm(d)
        self.moe = SparseMoELayer(d, hidden=(expert_hidden or d), n_experts=n_experts, top_k=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.moe(self.n2(x))
        return x


class SparseMoETransformer(nn.Module):
    """Sparse MoE Language Model (proxy ~1.3M or unseen scaled ~8.27M)."""
    def __init__(self, vocab_size: int = 256, d: int = 128, n_layers: int = 3,
                 n_heads: int = 4, n_kv_heads: int = 2, n_experts: int = 6,
                 expert_hidden: int = 96, max_seq: int = 256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([
            SparseMoEBlock(d, n_heads=n_heads, n_kv_heads=n_kv_heads,
                           n_experts=n_experts, expert_hidden=expert_hidden)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))


def build_sparse_moe_large(vocab_size: int = 256) -> SparseMoETransformer:
    """Unseen scaled ~8.27M Sparse MoE model (6 layers, 8 experts, Top-2)."""
    return SparseMoETransformer(
        vocab_size=vocab_size, d=256, n_layers=6, n_heads=8, n_kv_heads=2,
        n_experts=8, expert_hidden=192, max_seq=256,
    )


class LoRALinear(nn.Module):
    """Frozen base linear + trainable rank-r LoRA adapter (exact QLoRA/PEFT physics)."""
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


class LoRAAdaptedLM(nn.Module):
    """Frozen DenseGQATransformer with rank-16 LoRA adapters on all attention & MLP projections."""
    def __init__(self, vocab_size: int = 256, d: int = 256, n_layers: int = 4, r: int = 16):
        super().__init__()
        self.base = DenseGQATransformer(vocab_size=vocab_size, d=d, n_layers=n_layers, n_heads=4, n_kv_heads=2)
        for p in self.base.parameters():
            p.requires_grad_(False)
        for blk in self.base.blocks:
            blk.attn.wq = LoRALinear(blk.attn.wq, r=r)
            blk.attn.wk = LoRALinear(blk.attn.wk, r=r)
            blk.attn.wv = LoRALinear(blk.attn.wv, r=r)
            blk.attn.wo = LoRALinear(blk.attn.wo, r=r)
            blk.mlp.w12 = LoRALinear(blk.mlp.w12, r=r)
            blk.mlp.w3 = LoRALinear(blk.mlp.w3, r=r)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.base(idx)
