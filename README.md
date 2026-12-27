# NWL-1 (102K) + R5 Triton Kernel

**NWL-1** is a 102,357-parameter (`411 KB`) learned optimizer modulator trained on six small proxy models (`171K–600K` parameters) to modulate **Polar-Express NorMuon** and **Adam** updates. It is paired with **R5**, a single-launch flat-buffer Triton GPU kernel with FP16 quantized optimizer states.

**Summary of empirical findings (Tesla T4):**
- **Where it helps:** Outperforms our fixed-LR `NorMuon` and `AdamW` baselines on two short-horizon language-model runs (`YOCO-Medium 13.5M` at 120 steps and `SparseMoE-Large 14.4M` at 100 steps; unseen architectures/scales, same `TinyShakespeare` corpus as proxy training).
- **Where it loses:** Loses to `NorMuon` on vision (`ResNetTiny 4.0M` CIFAR-10, `WideConvAE 1.0M` MSE), `Qwen2.5-3B` 4-bit QLoRA (where `NWL-1` also requires `lr_mult=0.2`), and the 1,000-step `YOCO-Medium` run.
- **Self-scheduled decay:** Stage A trains the controller by imitating a hand-written cosine schedule given `total_steps`, allowing long runs to converge without an external LR scheduler (`ppl 5.41` vs `AdamW + CosineLR` `5.37` at 1,000 steps).
- **GPU runtime (`R5` kernel):** Reduces `NWL-1` optimizer latency by `12×–58×` over the eager Python implementation (`256 → 19.8 ms` on `YOCO-Medium`, `445 → 16.9 ms` on `SparseMoE-Large`, `~2500 → 43.3 ms` on 504 `Qwen2.5-3B` LoRA tensors) and cuts peak VRAM by `20–25%` with FP16 quantized states.

Official `v1.0` checkpoint (`nwl1-110k.safetensors`) is in `checkpoints/` and [GitHub Releases](https://github.com/tsuyu122/neural-weight-leap/releases). Full design notes and historical experiments are in [`PAPER_REPORT.md`](PAPER_REPORT.md).

---

## Architecture

- **GlobalGRU (`32d`)** — tracks 14 scale-invariant global metrics (`loss`, `ppl`, horizon progress `step / total_steps`, leap acceptance).
- **Cross-Layer Tensor Attention + TensorGRU (`80d`)** — runs once batched across all tensors using 16 per-tensor features (geometry, curvature cosines, `grad_zero_frac` for MoE sparsity, `is_low_rank` for LoRA/routers).
- **FiLM Micro-MLP (`h=12`) over Polar-Express NorMuon / Adam** — applies learned per-tensor step/weight-decay scaling and a `0.25×` residual correction on top of 5-step Polar-Express NorMuon (2D hidden matrices with `safe_aspect_scale`) or Adam (1D/embeddings/heads).
- **Reversible Line-Search Leap (optional)** — extrapolates a smoothed trajectory vector (`v_slow` + acceleration) with in-place doubling/backtracking verified on a probe batch.

---

## Main Benchmark Results (Tesla T4, Frozen `NWL-1` Checkpoint)

All short-horizon baselines use a single fixed LR per task (`AdamW`: `1e-3` on YOCO/MoE, `1.5e-3` on ResNetTiny, `2e-3` on WideConvAE, `2e-4` on QLoRA; `NorMuon`: `0.015` on short tasks, `0.005` Muon / `5e-4` Adam on QLoRA) and 2 seeds (`mean`). The actual winner in each row is **bolded**.

| Target Model (Scale / Data) | Steps | `AdamW` | `NorMuon (5-st)` | `NWL-1 (102K)` | Notes |
|---|---:|---:|---:|---:|---|
| `YOCO-Medium 13.5M` (unseen arch, same corpus) | 120 | `2.433` (`ppl 11.39`) | `2.068` (`ppl 7.91`) | **`1.954` (`ppl 7.06`)** | `NWL-1` wins short LM |
| `SparseMoE-Large 14.4M` (unseen arch, same corpus) | 100 | `2.496` (`ppl 12.14`) | `2.311` (`ppl 10.08`) | **`2.179` (`ppl 8.84`)** | `NWL-1` wins short MoE |
| `ResNetTiny 4.0M` (CIFAR-10, unseen data & arch) | 120 | `1.991` (`23.69%`) | **`1.323` (`51.95%`)** | `1.432` (`47.42%`) | `NorMuon` wins |
| `WideConvAE 1.0M` (CIFAR-10 MSE, unseen data & loss) | 120 | `0.2110` | **`0.0533`** | `0.0739` | `NorMuon` wins |
| `Qwen2.5-3B` QLoRA (`29.9M` LoRA, unseen book) | 50 | `1.952` (`ppl 7.04`) | **`1.932` (`ppl 6.90`)** | `1.955` (`ppl 7.06`) | `NWL-1` requires `lr_mult=0.2`; `1.0×` overshoots (`4.742`). *(Ran pre-`R5` at `2.5 s/step`; see `R5` timing below.)* |
| `YOCO-Medium 13.5M` (long horizon, CosineLR baselines) | 1,000 | `1.680` (`ppl 5.37`) | **`1.566` (`ppl 4.79`)** | `1.689` (`ppl 5.41`) | `NWL-1` uses no external scheduler (`end == best`) |

**Optional Line-Search Leap (2 seeds, separate run):** improved `ResNetTiny` (`44.29% → 46.55%`, `87.5–92.1%` accept), was neutral on `SparseMoE-Large` (`2.245 → 2.258`), and degraded the 2-seed mean on `YOCO-Medium` (`2.102 → 2.164` due to high variance on seed 202).

![Multi-Architecture Benchmarks](results/nwl1/fig_nwl1_zeroshot_suite.png)
![1,000-Step Long-Horizon Test](results/nwl1/fig_nwl1_long_horizon_1000.png)

---

## R5 Triton Kernel Runtime (Tesla T4, Native FP16 AMP)

The **R5** engine ([`src/triton_fused.py`](src/triton_fused.py)) fuses all tensors into **one global Pass-1 Triton launch** (moments + stats + direct Nesterov `g_nes` packing into pre-allocated BMM buffers), **zero-stack in-place `torch.baddbmm`** Polar-Express using native FP16 Tensor Cores on SM 7.5 (BF16 on SM 8.0+), and **one global Pass-2 Triton launch** (`BLOCK=256/W=4`, FP16 quantized optimizer states with identical 50-step validation loss `1.5654 vs 1.5654`).

| Model (Tesla T4) | `NWL-1` Initial Python | **`NWL-1` (`R5`, 5-st)** | `AdamW` | `NorMuon` *(serial PyTorch)* | Self-Speedup (`Initial → R5`) |
|---|---:|---:|---:|---:|---|
| `YOCO-Medium 13.5M` (total / opt) | `336.4` / `~256 ms` | **`44.5` / `19.8 ms`** *(3-st: `40.5` / `16.7`)* | `29.4` / `5.0 ms` | `78.2` / `53.9 ms` | **`7.6×` total (`12.9×` opt), `-20.4%` VRAM** |
| `SparseMoE-Large 14.4M` (142 tensors) | `581.6` / `~445 ms` | **`134.6` / `16.9 ms`** | `123.5` / `4.0 ms` | `270.4` / `150.9 ms` | **`4.3×` total (`26.3×` opt), `-25.5%` VRAM** |
| `Qwen2.5-3B` LoRA (504 tensors, opt-only) | `~2500 ms` | **`43.3 ms`** *(3-st: `36.8 ms`)* | `10.2 ms` | `785.4 ms` | **`57.8×` opt** (`+3.5–4.3%` est. total vs `AdamW`) |

*Note on `NorMuon` timing:* the `NorMuon` column uses the standard serial per-tensor loop in [`src/spectral.py`](src/spectral.py), whereas `R5` batches same-shape 2D matrices via `torch.baddbmm` + Triton. Speedups over `NorMuon` therefore reflect implementation differences, not lower algorithmic cost.

![Runtime Speed Progression](results/nwl1/fig_speed_progression.png)

---

## Quickstart

```bash
pip install -r requirements.txt
# Optional for Qwen2.5-3B 4-bit QLoRA:
pip install -r requirements-qlora.txt
```

```python
import torch
from safetensors.torch import load_file
from src.nwl1 import FastLiveNWL1Optimizer, NWL1Editor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
editor = NWL1Editor().to(device)
editor.load_state_dict(load_file("checkpoints/nwl1-110k.safetensors", device=str(device)))
editor.eval()

# Pass total_steps so the imitated internal cosine schedule matches your run length
opt = FastLiveNWL1Optimizer(my_model, editor, device, lr_mult=1.0, total_steps=num_steps)
# In training loop:
#   loss.backward()
#   opt.step(float(loss.item()))
```

Run tests (`14` unit tests, run in GitHub Actions CI) and scripts:

```bash
python -m unittest tests/test_nwl1_sanity.py tests/test_triton_fused.py tests/test_v3_sanity.py -v
python examples/quickstart_nwl1.py
python run_nwl1.py
```

---

## Limitations & Open Work

- **Modulator, not a from-scratch rule:** `NWL-1` modulates `Polar-Express NorMuon` and `Adam` updates with learned per-tensor scalars and a `0.25×` Micro-MLP residual.
- **Imitated schedule:** Internal decay is trained in Stage A by imitating a cosine schedule (`total_steps` input), rather than discovered purely from meta-gradients.
- **Baseline tuning & seeds:** Short-horizon benchmarks use 2 seeds and a single fixed LR per baseline (e.g., `AdamW` at `1.5e-3` on CIFAR-10 is untuned). A broader LR sweep, 5-seed runs, an unseen-corpus LM test, and a direct ablation against `NorMuon (lr=0.018 + Stage-A cosine)` are needed to separate learned modulation from the imitated recipe.
- **QLoRA scaling:** `Qwen2.5-3B` QLoRA currently requires `lr_mult=0.2` (`1.0×` diverges).
- **Master-weight dtype in `R5`:** `R5` updates contiguous FP32 master weights (with AMP compute and FP16 quantized states); native BF16/FP16 master weights automatically fall back to PyTorch.

---

## Repository Structure

| Path | Description |
|---|---|
| `checkpoints/nwl1-110k.safetensors`, `nwl1.pt` | Official `NWL-1 1.0` (`102,357` params, `411 KB`) |
| `src/nwl1.py`, `src/triton_fused.py` | `NWL1Editor`, `FastLiveNWL1Optimizer`, and the `R5` Triton kernel |
| `src/spectral.py` | `Polar Express + NorMuon` with `safe_aspect_scale` |
| `src/models_v4.py`, `src/models.py`, `src/datasets.py` | Proxy/target architectures and dataset loaders |
| `run_nwl1.py`, `scripts/run_nwl1_qlora_zeroshot.py` | Training, multi-arch benchmarks, and QLoRA evaluation |
| `results/nwl1/` | Raw benchmark JSONs and figures (`results/archive/` for older runs) |
| `tests/` | 14 unit tests (`test_nwl1_sanity.py`, `test_triton_fused.py`, `test_v3_sanity.py`) |
| `PAPER_REPORT.md` | Extended technical report and v1–v3 experimental history |
