"""
Drop-in PyTorch `torch.optim.Optimizer` Wrapper for NWL-1 + R5.1
==========================================================================
Usage:
    from nwl.optim import NWL1
    opt = NWL1(model, total_steps=1000)   # auto-loads bundled 411 KB checkpoint!

    for step in range(1000):
        opt.zero_grad(set_to_none=True)
        loss = compute_loss(model)
        loss.backward()
        opt.step(loss=loss)               # or opt.step() without loss!
"""

import os
import warnings
from typing import Callable, Iterable, Optional, Union

import torch
import torch.nn as nn
from safetensors.torch import load_file

from nwl.nwl1 import FastLiveNWL1Optimizer, NWL1Editor
from nwl.nwl2 import NWL2, NWL2Editor, load_nwl2_checkpoint  # re-export NWL2 alongside NWL1

__all__ = ["NWL1", "NWL2", "NWL2Editor", "load_nwl2_checkpoint"]


def _default_checkpoint_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("nwl1.5-110k.safetensors", "nwl1-110k.safetensors"):
        p = os.path.join(root, "checkpoints", name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "Could not find bundled NWL-1 safetensors checkpoint under checkpoints/. "
        "Pass `checkpoint_path=...` explicitly."
    )


class _ParamContainer(nn.Module):
    """Lightweight nn.Module adapter when a user passes raw `model.parameters()` instead of `model`."""
    def __init__(self, params: Iterable[torch.Tensor]):
        super().__init__()
        self.params = nn.ParameterList([
            p if isinstance(p, nn.Parameter) else nn.Parameter(p)
            for p in params
            if p.requires_grad
        ])


class NWL1(torch.optim.Optimizer):
    """
    Standard `torch.optim.Optimizer` backed by the frozen `NWL-1` (102K) neural
    modulator and the `R5.1` single-launch flat-buffer Triton GPU kernel.

    Args:
        model_or_params: `nn.Module` (recommended, preserves layer names for
            embedding/head/router detection) or iterable of trainable parameters.
        lr_mult: Global learning-rate multiplier (default `1.0`).
        total_steps: Expected total training steps so the imitated internal
            cosine schedule matches your run length (optional).
        checkpoint_path: Path to `.safetensors` or `.pt` checkpoint. If `None`,
            auto-loads the bundled `checkpoints/nwl1-110k.safetensors`.
        editor: Optional pre-loaded `NWL1Editor` instance.
        ns_steps: Polar-Express iterations (default `5`; `3` is ~15% faster).
        quant_states: Store momentum/velocity states in FP16 on CUDA (default `True`,
            saves 20-25% peak VRAM with identical validation loss).
        enable_leap: Allocate extra `v_slow`/`accel` buffers for `leap()` line search
            (default `False` to minimize VRAM; set `True` if calling `opt.leap(...)`).
        use_triton: Enable the `R5.1` Triton kernel on CUDA (default `True`).
    """

    def __init__(
        self,
        model_or_params: Union[nn.Module, Iterable[torch.Tensor]],
        lr_mult: float = 1.0,
        total_steps: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        editor: Optional[NWL1Editor] = None,
        ns_steps: int = 5,
        quant_states: bool = True,
        enable_leap: bool = False,
        use_triton: bool = True,
    ):
        if isinstance(model_or_params, nn.Module):
            model = model_or_params
            params = [p for p in model.parameters() if p.requires_grad]
        else:
            warnings.warn(
                "NWL1 received a parameter iterable instead of an `nn.Module`. Parameter names are lost, "
                "so embeddings/lm_head/routers/norms cannot be excluded from Polar-Express NorMuon by name. "
                "Pass the `nn.Module` directly (`NWL1(model, ...)`).",
                UserWarning,
                stacklevel=2,
            )
            params = [p for p in model_or_params if p.requires_grad]
            model = _ParamContainer(params)

        if not params:
            raise ValueError("NWL1 optimizer got an empty parameter list.")

        device = params[0].device
        defaults = dict(lr=lr_mult, lr_mult=lr_mult, total_steps=total_steps)
        super().__init__(params, defaults)

        if editor is None:
            ckpt = checkpoint_path or _default_checkpoint_path()
            editor = NWL1Editor().to(device)
            if ckpt.endswith(".safetensors"):
                sd = load_file(ckpt, device=str(device))
            else:
                raw = torch.load(ckpt, map_location=device, weights_only=True)
                sd = raw["editor_state_dict"] if isinstance(raw, dict) and "editor_state_dict" in raw else raw
            editor.load_state_dict(sd, strict=False)
            editor.eval()

        self._model = model
        self._editor = editor
        self._last_loss = 1.0
        self._engine = FastLiveNWL1Optimizer(
            model=model,
            editor=editor,
            device=device,
            ns_steps=ns_steps,
            lr_mult=lr_mult,
            total_steps=total_steps,
            use_compile=False,
            use_triton=use_triton,
            use_batched_normuon=True,
            quant_states=quant_states,
            enable_leap=enable_leap,
        )

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], torch.Tensor]] = None,
        loss: Optional[Union[float, torch.Tensor]] = None,
    ):
        """
        Perform a single optimization step.
        Compatible with both `opt.step(loss=loss)`, `opt.step(closure)`, and plain `opt.step()`.
        """
        ret_loss = None
        if closure is not None:
            with torch.enable_grad():
                ret_loss = closure()
            loss_val = float(ret_loss.detach().item())
        elif loss is not None:
            loss_val = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
        else:
            loss_val = self._last_loss

        self._last_loss = loss_val
        # Sync external LR schedulers (e.g. if user wraps NWL1 in a PyTorch LR scheduler modifying param_groups[0]["lr"])
        pg_lr = float(self.param_groups[0]["lr"])
        if abs(pg_lr - self._engine.lr_mult) > 1e-9:
            self._engine.set_lr_mult(pg_lr)

        self._engine.step(loss_val, use_amp=True)
        return ret_loss

    def leap(
        self,
        probe_fn: Callable[[nn.Module], float],
        alphas=(1.0, 0.5, 0.25, 0.125),
        min_conf: float = 0.05,
        try_double: bool = True,
    ) -> dict:
        """Optional reversible line-search leap (requires `enable_leap=True`)."""
        if not self._engine.enable_leap:
            raise RuntimeError("NWL1 was initialized with `enable_leap=False`. Pass `enable_leap=True` to use `leap()`.")
        return self._engine.leap_of_faith_binary_search(
            probe_fn=probe_fn, alphas=alphas, min_conf=min_conf, try_double=try_double
        )

    def state_dict(self) -> dict:
        base = super().state_dict()
        base["nwl1_engine"] = self._engine.state_dict()
        base["nwl1_last_loss"] = self._last_loss
        return base

    def load_state_dict(self, state_dict: dict) -> None:
        sd = dict(state_dict)
        eng_sd = sd.pop("nwl1_engine", None)
        self._last_loss = float(sd.pop("nwl1_last_loss", 1.0))
        super().load_state_dict(sd)
        if eng_sd is not None:
            self._engine.load_state_dict(eng_sd)
