"""Architecture-agnostic per-tensor metadata shared by the first prototype, NWL and the legacy editors."""

import math
from typing import List

import torch.nn as nn

from nwl.spectral import safe_aspect_scale


def extract_tensor_meta(model: nn.Module) -> List[dict]:
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_t = len(params)
    meta = []
    for i, (name, p) in enumerate(params):
        lname = name.lower()
        is_bias = 1.0 if lname.endswith(".bias") or lname == "bias" else 0.0
        is_norm = 1.0 if any(k in lname for k in ("norm", "gn", "ln", "bn")) else 0.0
        ndim = p.ndim
        if ndim >= 2:
            fan_out = p.shape[0]
            fan_in = int(p.numel() // max(p.shape[0], 1))
        else:
            fan_out = p.numel()
            fan_in = p.numel()
        meta.append({
            "name": name,
            "shape": tuple(p.shape),
            "numel": p.numel(),
            "ndim_norm": min(ndim, 4) / 4.0,
            "is_bias": is_bias,
            "is_norm": is_norm,
            "log_fan_in": math.log10(fan_in + 1.0) / 4.0,
            "log_fan_out": math.log10(fan_out + 1.0) / 4.0,
            "rel_depth": i / max(n_t - 1, 1),
        })
    return meta


def extract_tensor_meta_v4(model: nn.Module) -> List[dict]:
    """Extended architecture-agnostic tensor metadata (adds aspect & low-rank proxy)."""
    base = extract_tensor_meta(model)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    for m, (name, p) in zip(base, params):
        lname = name.lower()
        is_emb_or_head = (
            "emb" in lname or "lm_head" in lname or "head" in lname
            or "router" in lname
            or lname.endswith("fc2.weight") or lname.endswith("fc_out.weight")
        )
        is_muon_eligible = (
            p.ndim >= 2 and not is_emb_or_head and p.size(0) >= 8 and p.size(1) >= 8
        )
        if p.ndim >= 2:
            rows = p.shape[0]
            cols = max(int(p.numel() // max(rows, 1)), 1)
            ratio = max(rows / cols, cols / rows)
            log_aspect_clamped = math.log2(min(ratio, 64.0)) / 6.0  # [0, 1]
            is_low_rank = 1.0 if (min(rows, cols) <= 64 and max(rows, cols) >= 4 * min(rows, cols)) else 0.0
            aspect_scale = safe_aspect_scale(rows, cols, max_aspect_scale=2.0) if is_muon_eligible else 1.0
        else:
            log_aspect_clamped = 0.0
            is_low_rank = 0.0
            aspect_scale = 1.0
        m["is_muon_eligible"] = is_muon_eligible
        m["log_aspect_clamped"] = log_aspect_clamped
        m["is_low_rank"] = is_low_rank
        m["aspect_scale"] = aspect_scale
    return base
