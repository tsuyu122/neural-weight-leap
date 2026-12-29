"""Scale-invariant global loss features, including the `total_steps=None` stagnation signals."""

import math
from typing import Optional

import torch


class GlobalLossTrackerV2:
    def __init__(self, total_steps: Optional[int] = None):
        self.total_steps = total_steps
        self.reset()

    def reset(self):
        self.step = 0
        self.ema_short: Optional[float] = None
        self.ema_long: Optional[float] = None
        self.prev_loss: Optional[float] = None
        self.vel_ema: float = 0.0
        self.prev_rel_vel: float = 0.0
        self.var_ema: float = 1e-4
        self.best_loss: float = float("inf")
        self.steps_since_best: int = 0

    def to_dict(self) -> dict:
        return {
            "total_steps": self.total_steps,
            "step": self.step,
            "ema_short": self.ema_short,
            "ema_long": self.ema_long,
            "prev_loss": self.prev_loss,
            "vel_ema": self.vel_ema,
            "prev_rel_vel": self.prev_rel_vel,
            "var_ema": self.var_ema,
            "best_loss": self.best_loss,
            "steps_since_best": self.steps_since_best,
        }

    def load_dict(self, d: dict):
        for k, v in d.items():
            setattr(self, k, v)

    def update_and_get_features(
        self,
        loss_val: float,
        global_dw_norm: float,
        global_w_norm: float,
        device: torch.device,
    ) -> torch.Tensor:
        if not math.isfinite(loss_val):
            loss_val = self.ema_long if self.ema_long is not None else 5.0

        if self.ema_short is None:
            self.ema_short = loss_val
            self.ema_long = loss_val
            self.prev_loss = loss_val
            self.best_loss = loss_val
            self.steps_since_best = 0
            rel_vel = 0.0
            rel_accel = 0.0
        else:
            denom = abs(self.ema_long) + 1e-6
            rel_vel = (loss_val - self.prev_loss) / denom
            rel_accel = rel_vel - self.prev_rel_vel
            diff_sq = (rel_vel - self.vel_ema) ** 2
            self.vel_ema = 0.8 * self.vel_ema + 0.2 * rel_vel
            self.var_ema = 0.9 * self.var_ema + 0.1 * diff_sq
            self.ema_short = 0.5 * self.ema_short + 0.5 * loss_val
            self.ema_long = 0.92 * self.ema_long + 0.08 * loss_val
            if loss_val < self.best_loss - 1e-4:
                self.best_loss = loss_val
                self.steps_since_best = 0
            else:
                self.steps_since_best += 1
            self.prev_loss = loss_val
            self.prev_rel_vel = rel_vel

        self.step += 1
        r_short = max(min((loss_val / (abs(self.ema_short) + 1e-6)) - 1.0, 2.0), -2.0)
        r_long = max(min((loss_val / (abs(self.ema_long) + 1e-6)) - 1.0, 2.0), -2.0)
        loss_snr = max(min(self.vel_ema / (math.sqrt(self.var_ema) + 1e-5), 5.0), -5.0)
        log1p_loss = min(math.log1p(max(loss_val, 0.0)) / 3.0, 3.0)
        gap_best = max(min((loss_val - self.best_loss) / (abs(self.best_loss) + 1e-6), 2.0), -2.0)
        plateau_ratio = max(min((self.ema_short - self.best_loss) / (abs(self.best_loss) + 1e-6), 2.0), -1.0)
        stagnation = min(math.log1p(self.steps_since_best) / 5.0, 2.0)
        log_dw_w = max(min(math.log10(global_dw_norm / (global_w_norm + 1e-8) + 1e-8) / 4.0, 2.0), -3.0)
        log_step = min(math.log10(self.step + 1.0) / 4.0, 1.5)
        early = 1.0 if self.step <= 10 else 0.0

        if self.total_steps is not None and self.total_steps > 0:
            has_total = 1.0
            prog = min(float(self.step) / float(self.total_steps), 1.5)
        else:
            has_total = 0.0
            prog = 0.0

        return torch.tensor([
            r_short,
            r_long,
            max(min(rel_vel, 2.0), -2.0),
            max(min(self.vel_ema, 2.0), -2.0),
            max(min(rel_accel, 2.0), -2.0),
            loss_snr / 5.0,
            log1p_loss,
            gap_best,
            plateau_ratio,
            stagnation,
            early,
            log_dw_w,
            log_step,
            prog,
            has_total,
            min(math.sqrt(self.var_ema) * 5.0, 2.0),
        ], dtype=torch.float32, device=device)
