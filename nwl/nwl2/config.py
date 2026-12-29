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
    scale_invariant_meta: bool = False  # True in NWL-2.2+: zeros raw log_fan_in/out to prevent OOD width shrinkage
    scale_corr: bool = False            # True in NWL-2.6+: scales Micro-MLP corr by base_dir RMS & zeroes 2D bias!
    max_wd: float = 0.004               # Cap for learned decoupled weight decay (NWL-2.7+: 0.08 matches wd=0.05)
    wd_init_bias: float = -4.0          # Logit bias for g_wd sigmoid (init ~0.018*max_wd at -4.0)
    init_lr_2d: float = 0.018
    init_lr_low_rank: float = 0.0035
    init_lr_1d: float = 0.0025

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NWL2Config":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
