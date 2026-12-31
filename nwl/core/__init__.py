"""
NWL: a proof-of-concept learned optimizer and its meta-trainer.

A 1,004,656-parameter network (default config) modulates Polar-Express NorMuon and Adam updates,
per tensor and per parameter. ``NWL`` is a drop-in ``torch.optim.Optimizer``; on NVIDIA GPUs with
Triton it runs on the custom kernel in ``nwl.kernel``.
"""

from nwl.core.config import (
    NWLConfig,
    N_GLOBAL_F,
    N_PARAM_F,
    N_TENSOR_F,
)
from nwl.core.tracker import (
    GlobalLossTracker,
)
from nwl.core.editor import (
    NWLEditor,
    load_nwl_checkpoint,
    save_nwl_checkpoint,
)
from nwl.core.optimizer import (
    FastLiveNWLOptimizer,
    NWL,
)
from nwl.core.trainer import (
    train_nwl_persistent_pool,
)

__all__ = [
    "N_GLOBAL_F",
    "N_TENSOR_F",
    "N_PARAM_F",
    "NWLConfig",
    "GlobalLossTracker",
    "NWLEditor",
    "save_nwl_checkpoint",
    "load_nwl_checkpoint",
    "FastLiveNWLOptimizer",
    "NWL",
    "train_nwl_persistent_pool",
]
