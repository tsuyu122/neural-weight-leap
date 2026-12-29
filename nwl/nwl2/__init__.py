"""
NWL-2 + R6 Learned Optimizer Modulator & Persistent On-Policy Pool Trainer
==========================================================================
Upgrades over NWL-1:
  1. Scaled Cross-Layer Controller (`d_tensor=192`, `2x Transformer blocks`, `6 heads`,
     `SwiGLU FFN`, `GlobalGRU 64d`) -> ~650K-800K params (~2.5-3.2 MB), still < 2.5 ms/step!
  2. Physical curvature & alignment signals (zero extra kernel launches in R6):
     - `cautious_frac`: per-tensor fraction of `g * m1 > 0` + learnable soft Cautious gate
     - `spectral_cond`: `||A0||_F / trace(A0)` from step-0 Polar Express Gram matrix
  3. True `total_steps=None` support via stagnation features (`steps_since_best`,
     `plateau_ratio`, `has_total_steps` flag).
  4. Persistent On-Policy Pool Meta-Trainer (VeLO-style): maintains live model instances
     spanning steps 0..1500 advanced 100% by NWL-2 itself, unrolled for K=8..10 steps on
     held-out validation loss (50% with `total_steps=None`).
  5. Drop-in `NWL2(torch.optim.Optimizer)` with `state_dict()`/`load_state_dict()`.
"""

from nwl.nwl2.config import (
    NWL2Config,
    N_GLOBAL_F_V2,
    N_PARAM_F_V2,
    N_TENSOR_F_V2,
)
from nwl.nwl2.tracker import (
    GlobalLossTrackerV2,
)
from nwl.nwl2.editor import (
    NWL2Editor,
    load_nwl2_checkpoint,
    save_nwl2_checkpoint,
)
from nwl.nwl2.optimizer import (
    FastLiveNWL2Optimizer,
    NWL2,
)
from nwl.nwl2.trainer import (
    train_nwl2_persistent_pool,
)

__all__ = [
    "N_GLOBAL_F_V2",
    "N_TENSOR_F_V2",
    "N_PARAM_F_V2",
    "NWL2Config",
    "GlobalLossTrackerV2",
    "NWL2Editor",
    "save_nwl2_checkpoint",
    "load_nwl2_checkpoint",
    "FastLiveNWL2Optimizer",
    "NWL2",
    "train_nwl2_persistent_pool",
]
