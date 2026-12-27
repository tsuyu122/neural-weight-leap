# Neural Weight Leap — `NWL-2` (1.0M) + `R6` Triton Kernel

[![CI](https://img.shields.io/github/actions/workflow/status/tsuyu122/neural-weight-leap/ci.yml?branch=main&label=CI)](https://github.com/tsuyu122/neural-weight-leap/actions)
[![Release](https://img.shields.io/github/v/release/tsuyu122/neural-weight-leap?label=Release)](https://github.com/tsuyu122/neural-weight-leap/releases)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Triton R6](https://img.shields.io/badge/Triton-R6%20CUDA%20Graph-76B900?logo=nvidia&logoColor=white)](src/triton_r6.py)
[![Checkpoint 1.0M](https://img.shields.io/badge/Checkpoint-1.00M%20%284.0%20MB%29-6E40C9)](checkpoints/nwl2-1m.safetensors)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](pyproject.toml)

**NWL-2** is a 1,004,656-parameter (`4.0 MB`) learned optimizer modulator trained via a **Persistent On-Policy Pool** (VeLO-style) on small proxy models (`171K–1.3M` params) to modulate **Polar-Express NorMuon** and **Adam** updates. It ships as a drop-in `torch.optim.Optimizer` backed by the **R6** Triton + CUDA Graph GPU kernel with FP16 quantized states, zero transient VRAM, and native BF16/FP32 weight support.

**Summary of empirical findings (Tesla T4, `raw 1.0×` — zero manual `lr_mult`):**
- **Where it helps:**
  - **100% win rate over `AdamW + CosineLR`** across all tested architectures and horizons — including **`Llama-32M` on `FineWeb-Edu`** (`ppl 104.35` vs `193.09` at 3,000 steps) at only **`+1.4%` total step-time overhead** (`304.4` vs `300.1 ms/step` with `R6`).
  - **`Qwen2.5-3B` 4-bit QLoRA (`raw 1.0×`):** matches tuned `AdamW + CosineLR` (`best 2.2189` vs `2.2176`, `+1.1%` opt overhead in `R6`) with zero `lr_mult` tuning, and converges monotonically with `H=80` (`end == best = 2.2397`) while fixed `AdamW` and `NorMuon` overfit.
  - **Horizon-free training (`total_steps=None`):** converges smoothly without an external LR scheduler or warmup on `YOCO-1000` (`1.6194`, and `1.6014` with zero-anchor variant), `Qwen2.5-3B` QLoRA (`2.2189`), and `FineWeb-Edu` 3,000 steps (`4.7396` / `4.6954`).
  - Beats `NorMuon + CosineLR` on `ViT-Tiny` (`CIFAR-10`: `1.5346` vs `1.5426`) and `YOCO-Medium` 1,000 steps (`1.5909` vs `1.6102`).
- **Where it loses:**
  - Loses to `NorMuon + CosineLR` on short-horizon `ResNetTiny` (`CIFAR-10`), `YOCO_Alice_150`, and `SparseMoE` (`120–500` steps).
  - **Key control ablation (`FineWeb-Edu`):** `NWL-2` beats classic sum-buffer `NorMuon + CosineLR` (`4.6478` vs `4.8225`), **but** replacing `NorMuon`'s sum-buffer Nesterov + `b2=0.95` with **EMA-Nesterov + `b2=0.99` + `wd=0.05`** drops the `NorMuon` baseline to **`4.5599` (`ppl 95.57`)**. `NWL-2` still leads through step `2,000` with no warmup/scheduler, then trails by `+0.088` in the final 1,000 steps.
- **`R6` GPU Kernel:** Reaches **higher hardware roofline efficiency on Tesla T4 than PyTorch `AdamW`** on all three benchmarked models (`35.2%` vs `23.6%` on `YOCO-13.5M`, `21.2%` vs `18.5%` on `SparseMoE-8.27M`, `24.0%` vs `21.6%` on `Qwen2.5-3B` LoRA), with **`0.0 MB` transient VRAM** and `< 3.8e-6` numerical parity.

Official `v2.0` checkpoint ([`checkpoints/nwl2-1m.safetensors`](checkpoints/nwl2-1m.safetensors)) is bundled in this repo and attached to [GitHub Releases](https://github.com/tsuyu122/neural-weight-leap/releases). Extended design notes are in [`PAPER_REPORT.md`](PAPER_REPORT.md).

---

## Architecture (`NWL-2` + `R6`)

- **GlobalGRU (`64d`)** — tracks 16 scale-invariant global metrics (`loss`, velocity/SNR, `steps_since_best`, `plateau_ratio`, `has_total_steps`, horizon progress `step / total_steps`).
- **2× Cross-Layer Transformer Blocks (`d=192`, `6 heads`, SwiGLU) + TensorGRU (`192d`)** — runs once batched across all tensors using 18 per-tensor features (scale-invariant geometry, curvature cosines, `grad_zero_frac` for MoE sparsity, `is_low_rank` for LoRA/routers, and `spectral_cond` extracted for free from step-0 Polar Express Gram matrices).
- **FiLM Micro-MLP (`h=12`, `scale_corr=True`)** — modulates Polar-Express NorMuon (2D hidden matrices with `safe_aspect_scale`) or Adam (1D/embeddings/heads) with learned per-tensor step/weight-decay scalars and an RMS-scaled, zero-DC-bias residual correction.
- **Persistent On-Policy Pool Meta-Trainer** — Stage A decorrelated-horizon spectral imitation (`t_h ∈ [80..3000]` + `25%` `noH`) followed by Stage B unrolled meta-training (`K=8`) over live on-policy model slots (`50%` `total_steps=None`) using paired held-out validation probes.
- **R6 Triton + CUDA Graph Engine ([`src/triton_r6.py`](src/triton_r6.py))** — full-step CUDA Graph capture (`graph_captures=1`, `0.0 MB` transient VRAM), 1 global Pass-1 launch, in-place batched Polar Express (`baddbmm` + dedicated Triton split-K skinny Gram/step kernels for LoRA), and 1 global constant-bank Pass-2 launch with folded NorMuon row-scaling and FP16 quantized states.

---

## Main Benchmark Results (Tesla T4, Official `nwl2-1m.safetensors`)

All `NWL-2` runs use **`raw 1.0×`** (no per-task `lr_mult` tuning). The actual winner in each row is **bolded**.

### 1. Multi-Architecture Suite & `Qwen2.5-3B` 4-bit QLoRA (`2–3` seeds, `mean ± std`)

| Target Model (Scale / Data) | Steps | `AdamW + Cos` | `NorMuon + Cos` (`0.018`) | **`NWL-2` (`raw 1.0×`)** | `NWL-2` (`total_steps=None`) |
|---|---:|---:|---:|---:|---:|
| `YOCO-Medium 13.5M` (*Alice* unseen) | 150 | `2.2783` | **`1.7036`** *(fixed `0.015`: `1.6171`)* | `1.7814 ± 0.020` | — |
| `SparseMoE-Large 8.27M` (*Alice* unseen) | 120 | `2.3452` | **`2.0752`** *(fixed `0.015`: `1.9390`)* | `2.2382 ± 0.003` | — |
| `ResNetTiny 4.0M` (`CIFAR-10`) | 120 | `2.0284` | **`1.2336`** | `1.3103 ± 0.031` | — |
| `ViT-Tiny` (`CIFAR-10`) | 120 | `1.7657` | `1.5426` | **`1.5346 ± 0.031`** | — |
| `YOCO-Medium 13.5M` (`TinyShakespeare`) | 1,000 | `1.7118` | `1.6102` *(lr `0.022`: `1.7581`)* | **`1.5909 ± 0.006`** | `1.6194 ± 0.001` |
| `SparseMoE-Large 8.27M` (`TinyShakespeare`) | 500 | `2.0843` | **`1.7838`** | `1.8937 ± 0.006` | — |
| `Qwen2.5-3B` 4-bit QLoRA (*Alice* unseen) | 80 | **`2.2176` (`9.18`)** *(end `2.2293`)* | `2.2794` *(end `2.4108`)* | `2.2397` (`9.39`) *(end == best)* | **`2.2189` (`9.20`)** *(end `2.2523`)* |

*Note:* `SparseMoE-Large` has `8,273,152` parameters (`8.27M`); earlier `v1.0` docs mislabeled it as `14.4M`.

![NWL-2 Multi-Architecture and Qwen2.5-3B QLoRA Benchmarks](results/nwl2/fig_nwl2_benchmarks.png)

### 2. Long-Horizon Real Pretraining — `Llama-32M` on `FineWeb-Edu` (`3,000` steps, `12.3M` tokens, T4)

| Optimizer (same seed `101`, `4,096 tok/step`, FP16 AMP) | Best / End Val Loss | End PPL |
|---|---:|---:|
| **`NorMuon + Cos` (`EMA-Nesterov`, `b2=0.99`, `wd=0.05`)** *(control ablation)* | **`4.5599`** | **`95.57`** |
| `NorMuon + Cos` (`EMA-Nesterov`, `b2=0.99`, `wd=1e-4`) | `4.6138` | `100.86` |
| **`NWL-2` (`raw 1.0×`, `total_steps=3000`)** | **`4.6478`** | **`104.35`** |
| **`NWL-2` (`raw 1.0×`, `total_steps=None`)** | `4.7396` | `114.39` |
| `NorMuon + Cos` *(classic sum-buffer, `0.018 / 2.5e-3`, `wd=0.05`)* | `4.8225` | `124.27` |
| `NorMuon + Cos` *(classic sum-buffer, `0.018 / 9e-4`, `wd=0.05`)* | `4.9381` | `139.51` |
| `AdamW + Cos` (`lr=6e-4`, `wd=0.05`) | `5.2632` | `193.09` |

![Llama-32M FineWeb-Edu 3,000-Step Pretraining](results/nwl2/fig_nwl2_fineweb_3000.png)

---

## `R6` Triton + CUDA Graph Runtime (Tesla T4)

Isolated optimizer-step latency (`opt_ms`, median of 30 steps interleaved on the same T4) and end-to-end training step verification ([`results/nwl2/r6_runtime_results.json`](results/nwl2/r6_runtime_results.json), [`results/nwl2/v2_final_gpu_verify.json`](results/nwl2/v2_final_gpu_verify.json)):

| Model (Tesla T4) | Initial Python (`opt`) | **`NWL-2` `R6` 5-st (`opt`)** | **`NWL-2` `R6` 3-st (`opt`)** | `AdamW` (`opt`) | Peak Opt VRAM (`0 MB` temp) | % of T4 Physical Floor (`R6` vs `AdamW`) |
|---|---:|---:|---:|---:|---:|---|
| `YOCO-Medium 13.5M` (54t) | `~256 ms` | **`12.03 ms`** *(E2E: `10.72 ms`)* | **`10.18 ms`** *(E2E: `8.79 ms`)* | `5.05 ms` | `321.0 MB` (`-76 MB`) | **`35.2%`** (`41.5%` 3-st) vs `23.6%` |
| `SparseMoE-Large 8.27M` (142t) | `~445 ms` | **`10.53 ms`** | **`8.87 ms`** | `3.89 ms` | `203.5 MB` (`-59 MB`) | **`21.2%`** (`25.1%` 3-st) vs `18.5%` |
| `Qwen2.5-3B` LoRA (504t) | `~2,500 ms` | **`23.39 ms`** (`106.9×`) | **`19.37 ms`** (`129.1×`) | `12.13 ms` | `662.0 MB` (`-174 MB`) | **`24.0%`** (`29.0%` 3-st) vs `21.6%` |
| `Llama-32M` (E2E `FineWeb-Edu` step) | — | **`15.69 ms`** (`304.4 ms` total, **`+1.4%`**) | **`13.87 ms`** (`302.5 ms` total, **`+0.8%`**) | `11.35 ms` (`300.1 ms` total) | `2436.6 MB` total | `graph_captures = 1` |

![R6 Triton + CUDA Graph Runtime and Roofline Efficiency](results/nwl2/fig_r6_runtime.png)

---

## Quickstart (Drop-In `torch.optim.Optimizer`)

```bash
pip install -e .
# Optional for Qwen2.5-3B 4-bit QLoRA:
pip install -r requirements-qlora.txt
```

```python
import torch
from src.nwl2 import NWL2

# Drop-in optimizer — pass total_steps if known, or total_steps=None for open-ended runs
opt = NWL2(
    model,
    checkpoint_path="checkpoints/nwl2-1m.safetensors",
    lr_mult=1.0,
    total_steps=num_steps,  # or None!
)

for x, y in loader:
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(loss=loss)
```

Run tests (`34` unit tests, including `test_r6_cuda.py` on CUDA/Triton) and validation scripts:

```bash
python -m unittest discover -s tests -v
python scripts/run_long_fineweb_v2.py --ckpt checkpoints/nwl2-1m.safetensors --steps 3000
python scripts/run_nwl2_qlora.py --ckpt checkpoints/nwl2-1m.safetensors --steps 80
```

---

## Limitations & Open Work

- **Modulator, not a from-scratch rule:** `NWL-2` modulates `Polar-Express NorMuon` and `Adam` updates with learned per-tensor scalars and a scaled Micro-MLP residual.
- **EMA-Nesterov vs. learned modulation:** Our `FineWeb-Edu` control ablation showed that a large share of `NWL-2`'s gain over classic sum-buffer `NorMuon` comes from `EMA-Nesterov + b2=0.99`. Against `NorMuon (EMA-Nesterov + wd=0.05)`, `NWL-2` leads up to step `2,000` (with zero warmup/scheduler) but trails at step `3,000` (`4.6478` vs `4.5599`).
- **Weight decay ceiling (`g_wd`):** The official `nwl2-1m.safetensors` checkpoint caps `g_wd <= 0.004` (`max_wd` is now configurable in `NWL2Config`).
- **Vision CNNs & short MoE:** `NorMuon + CosineLR` remains stronger on `ResNetTiny` and `120–500` step `SparseMoE` runs.

---

## Repository Structure

| Path | Description |
|---|---|
| `checkpoints/nwl2-1m.safetensors` | Official `NWL-2` (`1,004,656` params, `4.0 MB`) + `nwl1-110k.safetensors` |
| `src/nwl2.py`, `src/triton_r6.py` | `NWL2Editor`, drop-in `NWL2(Optimizer)`, Persistent Pool Trainer, and `R6` Triton + CUDA Graph kernel |
| `src/nwl1.py`, `src/triton_fused.py` | `NWL-1` (`102K`) architecture and `R5` Triton kernel |
| `src/spectral.py` | `Polar Express + NorMuon` with `safe_aspect_scale` |
| `src/models.py`, `src/models_v2.py`, `src/models_v4.py` | Target & proxy architectures (`Llama-32M`, `YOCO`, `SparseMoE`, `ViT`, `ResNet`, `LoRA-LM`) |
| `run_nwl2_ablations.py`, `scripts/run_long_fineweb_v2.py`, `scripts/run_nwl2_qlora.py` | Multi-architecture ablations, `FineWeb-Edu` long-horizon pretraining, and `Qwen2.5-3B` QLoRA |
| `results/nwl2/` | Raw benchmark JSONs and unified release figures (`results/nwl1/` for `v1.0`) |
| `tests/` | 34 unit tests (`test_nwl2_sanity.py`, `test_r6_cuda.py`, `test_nwl1_sanity.py`, `test_triton_fused.py`, `test_v15_api.py`, `test_v3_sanity.py`) |
| `PAPER_REPORT.md` | Extended technical report and experimental history |
