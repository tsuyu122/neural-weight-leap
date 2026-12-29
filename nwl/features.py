"""Architecture-agnostic per-tensor metadata shared by NWL-1, NWL-2 and the legacy editors."""

import math
from typing import List

import torch.nn as nn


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
