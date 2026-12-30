# Neural Weight Leap

[![CI](https://github.com/tsuyu122/neural-weight-leap/actions/workflows/ci.yml/badge.svg)](https://github.com/tsuyu122/neural-weight-leap/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A learned optimizer for PyTorch. **NWL-2** is a 1,004,656-parameter network that modulates
[Polar-Express](https://arxiv.org/abs/2505.16932) NorMuon (a Muon variant that orthogonalizes each
row-normalized gradient with a fixed polynomial iteration) and Adam updates, per tensor and per
parameter. It is a drop-in `torch.optim.Optimizer`. **R6** is the name of its GPU kernel, the sixth
revision of the Triton + CUDA-Graph implementation for NVIDIA cards.

**Where it helps:** it needs no user-defined learning-rate schedule and no tuning, and finished well below AdamW and
classic (sum-buffer) NorMuon in the longest run here, Llama-32M on FineWeb-Edu.

**Where it does not:** a NorMuon control with the same momentum form, a 0.99 second factor and
`wd=0.05` beat it in that run (4.5599 vs 4.6478; 4.5645 vs 4.6494 in a 3-seed re-run), and NorMuon + cosine
beats it on most short tasks.

## Status

Research project. The released checkpoint is `checkpoints/nwl2-1m.safetensors`. An NWL-2.5 candidate
aimed at the gap above did not pass its release criterion ([negative result](docs/nwl25-results.md)).

## Results

Loss at the end of training, lower is better. NWL-2 runs with `lr_mult=1.0`; the baselines use a
cosine schedule. Measured on a Tesla T4. YOCO is a small decoder-decoder language model after
[You Only Cache Once](https://arxiv.org/abs/2405.05254).

| Task | Steps | Seeds | AdamW | Strongest baseline on record | NWL-2 |
|---|---:|---:|---:|---:|---:|
| Llama-32M, FineWeb-Edu | 3,000 | 1 | 5.2632 | **4.5599** (NorMuon, EMA momentum, wd=0.05) | 4.6478 |
| Qwen2.5-3B QLoRA, best loss | 80 | 1 | **2.2176** | AdamW | 2.2189 (`total_steps=None`) |
| YOCO 13.5M, TinyShakespeare | 1,000 | 2 | 1.7118 | 1.7581 (NorMuon) | **1.5909** |
| ViT-Tiny, CIFAR-10 | 120 | 3 | 1.7657 | 1.5578 (NorMuon) | **1.5346** |
| YOCO 13.5M, Alice | 150 | 3 | 2.2783 | **1.6482** (NorMuon) | 1.7814 |
| SparseMoE 8.27M, Alice | 120 | 3 | 2.3452 | **2.0106** (NorMuon) | 2.2382 |
| SparseMoE 8.27M, TinyShakespeare | 500 | 2 (AdamW 1) | 2.0843 | **1.7991** (NorMuon) | 1.8937 |
| ResNetTiny 4.0M, CIFAR-10 | 120 | 3 | 2.0284 | **1.2423** (NorMuon) | 1.3103 |

In the FineWeb-Edu run, classic NorMuon reached 4.8225. The QLoRA difference and the ViT difference
are too small to call. The released checkpoint was trained by
[`scripts/original/train_nwl2_release.py`](scripts/original/train_nwl2_release.py) and the strongest
control is [`scripts/original/fineweb_ema_control.py`](scripts/original/fineweb_ema_control.py), both
recovered from the session history and not re-run since. Full tables, controls and the numbers that
have no raw file are in [`docs/nwl2-report.md`](docs/nwl2-report.md).

### Cost of the optimizer step

| Model (Tesla T4) | AdamW | NWL-2 with R6 |
|---|---:|---:|
| YOCO 13.5M, optimizer step only | 5.05 ms | 12.03 ms |
| SparseMoE 8.27M, optimizer step only | 3.89 ms | 10.53 ms |
| Qwen2.5-3B LoRA, optimizer step only | 12.13 ms | 23.39 ms |
| Llama-32M, optimizer step / full training step | 11.35 / 300.1 ms | 15.69 / 304.4 ms (+1.4%) |

The optimizer itself is 2 to 3 times slower than AdamW in the first three rows; how much that matters
depends on how expensive forward and backward are. Relative to its own memory-bandwidth floor R6 is
more efficient than AdamW (35% vs 24% on YOCO).

The two full-step figures on record for Llama-32M are not the same setup:

| Run | Tokens per step | Steps timed | R6 code | AdamW | NWL-2 |
|---|---|---:|---|---:|---:|
| Kernel benchmark | 8,192 (batch 8, length 256, 4 accumulation) | 20 | final | 300.1 ms | 304.4 ms (+1.4%) |
| 3,000-step FineWeb run | 4,096 (batch 8, length 256, 2 accumulation) | 3,000 | before the R6 optimization | 170.0 ms | 197.7 ms (+16%) |

The long run has not been re-timed with the final kernel.

## Install

Python 3.9+ and PyTorch 2.1+. The checkpoints live in the repository, so install from a clone:

```bash
git clone https://github.com/tsuyu122/neural-weight-leap
cd neural-weight-leap
pip install -e .
pip install triton                      # optional: R6 kernel (NVIDIA GPU)
pip install -r requirements-qlora.txt   # optional: QLoRA benchmark
```

Without CUDA and Triton the optimizer runs on a plain PyTorch path, which is much slower.

## Usage

```python
import torch
from nwl.nwl2 import NWL2

opt = NWL2(
    model,  # pass the module, not model.parameters(): layer names select the update rule
    checkpoint_path="checkpoints/nwl2-1m.safetensors",
    total_steps=num_steps,  # optional horizon, see below
)

for x, y in loader:
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(loss=loss)  # the loss is an input of the optimizer
```

`total_steps` is not a schedule you have to design: it only tells the network how far along the run
is (two of its 16 loss features). With `None` those are zero and the network relies on its
loss-plateau features instead. What that cost or gained where both were measured:

| Task | `total_steps` set | `None` |
|---|---:|---:|
| Llama-32M, FineWeb-Edu | 4.6478 | 4.7396 |
| YOCO 13.5M, TinyShakespeare | 1.5909 | 1.6194 |
| Qwen2.5-3B QLoRA, best loss | 2.2397 | 2.2189 |

With `GradScaler`, call `opt.set_loss(loss)` before `scaler.step(opt)`.

Version 2.1.0 renamed the package: `from src.nwl2 import NWL2` is now `from nwl.nwl2 import NWL2`.
Checkpoints are unchanged.

## Limitations

- It modulates NorMuon and Adam; it is not an update rule learned from scratch.
- Most results are from 1 to 3 seeds on one GPU model (T4), at small scale.
- The released checkpoint caps learned weight decay at 0.004.
- NorMuon + cosine is stronger on the vision CNN and on the short SparseMoE and YOCO tasks.
- The original training and control scripts are published as recovered, but have not been re-run
  from this repository.
- R6 is tested on a T4 only, and its tests do not run in CI.

## Development

```bash
pip install -e ".[dev]"
ruff check .
python -m unittest discover -s tests -v            # CUDA tests are skipped without a GPU
python -m unittest discover -s legacy/tests -t .
python examples/quickstart_nwl2.py
```

| Path | Contents |
|---|---|
| `nwl/nwl2/` | NWL-2 config, loss tracker, editor network, optimizer, meta-trainer |
| `nwl/triton_r6/` | R6 host code and Triton kernels |
| `nwl/nwl1.py`, `nwl/triton_fused.py`, `nwl/optim.py` | NWL-1 (102K) and its R5 kernel |
| `nwl/spectral.py` | Polar Express and the NorMuon baseline |
| `nwl/models*.py`, `nwl/datasets.py`, `nwl/data_v2.py` | Benchmark models and data |
| `scripts/`, `run_nwl1.py`, `run_nwl2_ablations.py` | Benchmarks and the NWL-2.5 experiment |
| `scripts/original/` | Scripts behind the published checkpoint and control |
| `results/` | Raw JSON results and figures |
| `legacy/` | v1 to v3, kept for reproducibility |
| `docs/` | [NWL-2 report](docs/nwl2-report.md), [history](docs/history.md) |

## License

MIT, see [`LICENSE`](LICENSE).
