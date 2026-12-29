"""NWL-2 hyperparameters and feature dimensions."""

from dataclasses import asdict, dataclass


N_GLOBAL_F_V2 = 16


N_TENSOR_F_V2 = 18  # 16 from v4 + [cautious_frac, spectral_cond]


N_PARAM_F_V2 = 8    # [g_enc, m1_enc, m2_enc, log_rms_g, adam_dir, w_norm, sign_g, u_normuon]


@dataclass
class NWL2Config:
    h_global: int = 64
    d_tensor: int = 192
    n_blocks: int = 2
    n_heads: int = 6
    h_micro: int = 12
    use_cautious: bool = False
    use_spectral_cond: bool = True
    scale_invariant_meta: bool = False  # zero the raw log_fan_in/out to prevent OOD width shrinkage
    scale_corr: bool = False            # scale the Micro-MLP correction by base_dir RMS and remove its 2D DC bias
    max_wd: float = 0.004               # cap for the learned decoupled weight decay
    wd_init_bias: float = -4.0          # Logit bias for g_wd sigmoid (init ~0.018*max_wd at -4.0)
    init_lr_2d: float = 0.018
    init_lr_low_rank: float = 0.0035
    init_lr_1d: float = 0.0025
    # Base direction of the Polar-Express NorMuon branch. The defaults reproduce NWL-2.
    #   "ema": g_nes = g + 0.95 * EMA(g), bias-corrected (what NWL-2 does)
    #   "sum": g_nes = g + 0.95 * sum-buffer momentum (classic NorMuon; PyTorch path only, no R6)
    base_momentum: str = "ema"
    base_beta2: float = 0.95            # EMA factor of the NorMuon per-row variance

    def __post_init__(self):
        if self.base_momentum not in ("ema", "sum"):
            raise ValueError(f"base_momentum must be 'ema' or 'sum', got {self.base_momentum!r}")
        if not 0.0 <= self.base_beta2 < 1.0:
            raise ValueError(f"base_beta2 must be in [0, 1), got {self.base_beta2}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NWL2Config":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
