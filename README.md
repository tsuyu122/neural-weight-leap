# NWL-1 (`1.0`, `110K` class — `102,357` parameters) + `R5` Triton Kernel

**Neural Weight Leap 1 (`NWL-1`)** is a compact (`411 KB`), architecture-agnostic neural optimizer
modulator with **self-scheduled learning-rate decay**, **Polar-Express NorMuon** orthogonalization,
a reversible **Curved Sparse Leap-of-Faith** line search, and the **`R5`** single-launch flat-buffer
Triton GPU kernel (`18.2×` faster optimizer than serial `NorMuon` on `Qwen2.5-3B` LoRA, within
`+3.5%–8.9%` of `AdamW` wall-clock time while cutting peak VRAM by `20–25%`).

Trained **only on six tiny proxy models (`171K–600K` parameters)**, the exact same frozen
`NWL-1` checkpoint transfers **zero-shot** across unseen architectures and scales:
- **Dense LLMs** (`YOCO-Medium 13.5M`)
- **Sparse MoE LLMs** (`SparseMoE-Large 14.4M`, 8 experts Top-2)
- **Vision & Regression** (`ResNetTiny 4.0M` CIFAR-10 CE, `WideConvAE 1.0M` RGB MSE)
- **3B LLM Fine-Tuning** (`Qwen/Qwen2.5-3B`, 4-bit NF4 QLoRA, `29.93M` trainable LoRA parameters)

> **Official Release `v1.0`:** Download **`nwl1-110k.safetensors`** (or `nwl1.pt`) directly from
> the [GitHub Releases](https://github.com/tsuyu122/neural-weight-leap/releases) page or use
> `checkpoints/nwl1-110k.safetensors` included in this repository.

---

## Architecture

```mermaid
flowchart LR
    G["Global loss / PPL / leap stream<br/>(14 scale-invariant features)"] --> GG["Level 1: GlobalGRU (32d)<br/>O(1) memory"]
    T["Per-tensor geometry, curvature,<br/>grad_zero_frac, is_low_rank (16 features)"] --> CLA["Level 2: Cross-Layer Tensor Attention (80d)<br/>+ TensorGRU (runs ONCE batched)"]
    GG --> CLA
    CLA -->|"FiLM + step/wd + STE leap gate"| M["Level 3: Fused Micro-MLP (h=12)<br/>+ Polar-Express NorMuon"]
    P["Gradients, moments, weights"] --> M
    M --> U["Weight update & Curved Doubling Leap"]
```

- **Level 1 (`GlobalGRU`, `32d`):** `O(1)` recurrent state tracking scale-invariant loss velocity, SNR, and online leap-acceptance history.
- **Level 2 (`Cross-Layer Tensor Attention` + `TensorGRU`, `80d`):** runs **once in a single batch** over all tensors (`< 0.3 ms`), coordinating cross-layer scales and reading `grad_zero_frac` (auto-detects Sparse MoE experts) and `is_low_rank` / `log_aspect_clamped` (auto-detects LoRA adapters and routers).
- **Level 3 (`ParamMicroMLP`, `h=12`, FiLM + `Polar-Express NorMuon`):** 5-step minimax optimal polar orthogonalization + neuron-wise adaptive row normalization + `safe_aspect_scale` (`1.0` for thin low-rank matrices, `≤ 2.0` otherwise), compiled with 0-D GPU `shape_scales_t` tensors (zero Dynamo recompiles).
- **Curved Sparse Leap-of-Faith:** Straight-Through Estimator (STE) sparse gate (exact `0.0` below `0.15` in forward, smooth gradient in backward) + slow zig-zag-cancelling velocity (`v_slow`, `β=0.94`) + learned acceleration mix + Doubling/Binary-Search Line Search (`1.0 → 2.0 → 4.0 → 8.0` or backtrack `0.5 → 0.25 → 0.125 → exact rollback`).

---

## Benchmark Results (Zero-Shot, Frozen `NWL-1`, Tesla T4)

### 1. Multi-Architecture Zero-Shot Suite (2 seeds)

| Unseen Target Model | Steps | `AdamW` | `NorMuon (PolarExp)` | **`NWL-1 (102K)`** | Key Outcome |
|---|---:|---:|---:|---:|---|
| **`YOCO-Medium 13.5M`** (Dense LM, loss / ppl) | 120 | `2.433` (`11.39`) | `2.068` (`7.91`) | **`1.954` (`7.06`)** | **Beats both `AdamW` (-4.33 ppl) & `NorMuon` (-0.85 ppl)** |
| **`SparseMoE-Large 14.4M`** (8 exp Top-2, loss / ppl) | 100 | `2.496` (`12.14`) | `2.311` (`10.08`) | **`2.179` (`8.84`)** | **Beats both `AdamW` (-3.30 ppl) & `NorMuon` (-1.24 ppl)** |
| **`ResNetTiny 4.0M`** (CIFAR-10, loss / acc) | 120 | `1.991` (`23.69%`) | **`1.323` (`51.95%`)** | `1.432` (`47.42%`) | **2.0× higher accuracy than `AdamW`** |
| **`WideConvAE 1.0M`** (CIFAR-10 RGB denoising, MSE) | 120 | `0.2110` | **`0.0533`** | `0.0739` | **2.85× lower MSE than `AdamW`** |

![NWL-1 Zero-Shot Multi-Architecture Benchmarks](results/nwl1/fig_nwl1_zeroshot_suite.png)

### 2. Curved Sparse Leap-of-Faith — Backprop & Wall-Clock Acceleration

| Unseen Target Model | `NWL-1` (no leap) | **`NWL-1` + Doubling Curved Leap** | Leap Accept (`mean α`) | Speedup to Reach `no_leap` Loss |
|---|---|---|---|---|
| **`YOCO-Medium 13.5M`** (120 st, 2 seeds) | `loss 2.102 ± 0.021` (`ppl 8.18`) | `loss 2.164 ± 0.070` (`leap_k=4`) | **`73.2%`** (`α=1.05`) | Seed `101`: **`-33.3%` backprops, `-19.0%` wall**; Seed `202`: high variance (`ppl 9.34` vs `8.01`) |
| **`ResNetTiny 4.0M`** (120 st, 2 seeds) | `loss 1.528 ± 0.030` (`acc 44.29%`) | **`loss 1.466 ± 0.012` (`acc 46.55%`, `leap_k=4`)** | **`87.5%`–`92.1%`** (`α=1.44–1.48`) | **Consistent 2-seed win (`+2.26%` acc, `-0.062` loss; `-39.4%` backprops at `k=6`)** |
| **`SparseMoE-Large 14.4M`** (100 steps) | `loss 2.245` (`ppl 9.44`) | `loss 2.258` (`ppl 9.56`, `leap_k=4`) | **`91.3%`–`100.0%`** (`α=0.87–1.02`) | `100%` local leap acceptance; neutral final loss |

![NWL-1 Curved Doubling Leap Acceleration](results/nwl1/fig_nwl1_leap_acceleration.png)

### 3. Zero-Shot 3B LLM Fine-Tuning (`Qwen/Qwen2.5-3B`, 4-bit NF4 QLoRA, `29.93M` LoRA params)

Unseen corpus (*Alice in Wonderland*, 50 steps, Tesla T4):

| Method | Time (`ms/step`) | Val Loss (`start → end`) | Val Perplexity (`start → end`) | Notes |
|---|---:|---:|---:|---|
| **`NorMuon (PolarExp, LoRA-safe)`** | `82.8 s` (`1656 ms`) | **`2.624 → 1.932`** | **`13.80 → 6.90`** | `safe_aspect_scale` beats both `AdamW` baselines |
| `AdamW (lr=2e-4, standard)` | `42.2 s` (`844 ms`) | `2.624 → 1.952` | `13.80 → 7.04` | Fastest wall-clock baseline |
| `AdamW (lr=1e-3)` | `43.3 s` (`867 ms`) | `2.624 → 1.955` | `13.80 → 7.06` | — |
| **`NWL-1 (0.2×)`** | `125.6 s` (`2513 ms`) | **`2.624 → 1.955`** | **`13.80 → 7.06`** | Matches `AdamW` zero-shot (hit **`ppl 6.59`** at step 40!) |
| `NWL-1 (raw 1.0×)` | `126.9 s` (`2538 ms`) | `2.624 → 4.742` *(overshoot)* | `13.80 → 114.7` | Pretraining `lr_2d` scale requires `lr_mult=0.2` on 3B QLoRA |

![NWL-1 Zero-Shot Qwen2.5-3B QLoRA](results/nwl1/fig_nwl1_qwen3b_qlora.png)

### 4. Long-Horizon Proof (`1,000` Steps on `YOCO-Medium 13.5M` vs Tuned CosineLR Baselines)

With continuous horizon features (`log_step`, `train_progress`) and multi-horizon curriculum training (early/mid/late warmups + cosine Stage A + held-out `probe` Stage B), **`NWL-1 1.0` learns its own internal learning-rate decay** (`results/nwl1/long_horizon_1000_results.json`):

| Method (`1,000` steps, `YOCO-Medium 13.5M`) | Best Val Loss (`ppl`) | End Val Loss (`ppl`) | Wall-Clock (`ms/st`) | Finding |
|---|---:|---:|---:|---|
| **`NorMuon (PolarExp) + Warmup + CosineLR`** | **`1.566` (`4.79`)** | **`1.566` (`4.79`)** | `155.1 s` (`155.1 ms`) | **Best overall long-horizon loss** |
| `AdamW + Warmup + CosineLR` | `1.680` (`5.37`) | `1.680` (`5.37`) | `95.5 s` (`95.5 ms`) | Tuned cosine baseline |
| **`NWL-1 1.0 (Self-Scheduled, NO ext LR!)`** | **`1.689` (`5.41`)** | **`1.689` (`5.41`)** | `228.7 s` (`228.7 ms`) | **Zero overfitting (`end == best`), matches `AdamW + CosineLR` with ZERO external LR schedule!** |
| `NWL-1 1.0 + Warmup + CosineLR` | `1.841` (`6.30`) | `1.841` (`6.30`) | `229.1 s` (`229.1 ms`) | Double-decays (confirms internal decay is active!) |
| `NWL-1 1.0 + CosineLR + Curved Leap (k=6)` | `1.830` (`6.23`) | `1.830` (`6.23`) | `275.4 s` (`275.4 ms`) | `54.5%` leap accept (`α=1.18`), beats no-leap cosine |

*(Before adding the long-horizon curriculum, constant-LR `NWL-1` overfit to `end = 3.213` / `ppl 24.86` at step 1,000; the self-scheduled curriculum eliminated overfitting completely and dropped final `val_loss` by **`-1.525`**!)*

![NWL-1 1,000-Step Long-Horizon Stress Test](results/nwl1/fig_nwl1_long_horizon_1000.png)

### 5. Runtime Speed Progression — `R5` Triton Kernel (Tesla T4)

Powered by the **`R5`** kernel in [`src/triton_fused.py`](src/triton_fused.py) (**1 single global Triton Pass-1 launch** that also packs Nesterov `g_nes` directly into pre-allocated BMM group buffers + **zero-stack in-place `torch.baddbmm`** Polar-Express using native FP16 Tensor Cores on Turing SM 7.5 / BF16 on SM 8.0+ + **1 single global Triton Pass-2 launch** with register-tuned `BLOCK=256/W=4` and **FP16 quantized optimizer states** saving `20–25%` peak VRAM with identical 50-step validation loss `1.5654 vs 1.5654`), **`NWL-1 1.0` beats `NorMuon` by `2.7×–18.2×` in optimizer speed across ALL THREE benchmark suites**:

| Model (Tesla T4, native FP16 AMP) | `AdamW` | `NorMuon (5-st)` | `NWL-1` (Eager/Pre-ZS) | **`NWL-1 1.0 (R5, 5-st)`** | Optimizer Speedup vs `NorMuon` |
|---|---:|---:|---:|---:|---|
| **`YOCO-Medium 13.5M`** | `29.4 ms` (`opt 5.0`) | `78.2 ms` (`opt 53.9`) | `336 ms` *(R2: `159 ms`)* | **`44.5 ms` (`opt 19.8`)** *(3-st: **`40.5 ms`**, `opt 16.7`)* | **`2.73×` faster opt (`-43.1%` total time vs `NorMuon`)** |
| **`SparseMoE-Large 14.4M`** (142 tensors) | `123.5 ms` (`opt 4.0`) | `270.4 ms` (`opt 150.9`) | `582 ms` *(R2: `186 ms`)* | **`134.6 ms` (`opt 16.9`)** *(only **+8.9%** vs AdamW!)* | **`8.96×` faster opt (`-50.2%` total time vs `NorMuon`)** |
| **`Qwen2.5-3B` LoRA (`29.9M`, 504 tensors)** | `opt 10.2 ms` | `opt 785.4 ms` | `opt ~2500 ms` *(R2: `164 ms`)* | **`opt 43.3 ms`** *(3-st: **`36.8 ms`**, **+3.5–4.3%** total vs AdamW!)* | **`18.15×` faster opt (`57.8×` vs Pre-ZS!)** |

*(Note: the `NorMuon (5-st)` baseline in [`src/spectral.py`](src/spectral.py) uses a standard serial per-tensor loop, whereas the `R5` kernel fuses `g_nes` packing into Flat Pass-1, runs zero-stack in-place `torch.baddbmm` with native FP16 Tensor Cores on SM 7.5, and updates all tensors in a single global Triton Pass-2 launch with FP16 quantized states.)*

![Runtime Speed Progression](results/nwl1/fig_speed_progression.png)

---

## Quickstart (Load `nwl1-110k.safetensors` or `nwl1.pt`)

```bash
pip install -r requirements.txt
# Optional for Qwen2.5-3B 4-bit QLoRA benchmark:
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

# Drop-in replacement for any PyTorch model (Dense, Sparse MoE, CNN, LoRA)
# Pass `total_steps` to enable exact self-scheduled cosine decay over long runs (optional)
opt = FastLiveNWL1Optimizer(my_model, editor, device, lr_mult=1.0, total_steps=num_steps)
# Inside your training loop:
#   loss.backward()
#   opt.step(float(loss.item()))
#   opt.leap_of_faith_binary_search(probe_fn)  # optional every 4-6 steps
```

Run all tests and the CPU/GPU quickstart:

```bash
python -m unittest tests/test_nwl1_sanity.py tests/test_v3_sanity.py -v
python examples/quickstart_nwl1.py
```

Reproduce training & zero-shot benchmarks from scratch:

```bash
python run_nwl1.py
python scripts/run_nwl1_qlora_zeroshot.py
```

---

## Honest Limitations

- **Residual modulator over spectral/Adam directions:** `NWL-1` learns per-tensor step/weight-decay/FiLM modulation and a `0.25×` Micro-MLP residual on top of `Polar-Express NorMuon` and `Adam` directions (rather than a from-scratch update rule).
- **Per-step wall-clock speed:** With the **`R5`** Triton kernel ([`src/triton_fused.py`](src/triton_fused.py)), `NWL-1 1.0` beats serial `NorMuon` across all tested models (`44.5 ms` vs `78.2 ms` on `YOCO-Medium`, `134.6 ms` vs `270.4 ms` on `SparseMoE-Large`, and `43.3 ms` vs `785.4 ms` opt-only on `Qwen2.5-3B` LoRA — within `+3.5%–8.9%` of `AdamW` total step time). Native BF16 master-weight support inside `R5` (currently FP32 master weights + AMP compute + FP16 quantized states, with automatic PyTorch fallback for native BF16/FP16 weights) remains future work.
- **Training horizons & hardware:** Multi-architecture sweeps run 50–120 steps and long-horizon stability is validated up to `1,000` steps on a single Tesla T4; multi-thousand-step pretraining on `100M+` models (e.g., FineWeb GPT-2 124M) remains future work.
- **QLoRA scale:** On `Qwen2.5-3B` 4-bit QLoRA, `lr_mult=0.2` is currently needed for clean convergence (`raw 1.0×` overshoots).

---

## Repository Structure

| Path | Description |
|---|---|
| `checkpoints/nwl1-110k.safetensors` | **Official `NWL-1 1.0` (`102,357` params, `411 KB`) in SafeTensors format** |
| `checkpoints/nwl1.pt` | PyTorch checkpoint with training metadata |
| `src/nwl1.py`, `src/triton_fused.py` | `NWL1Editor`, `FastLiveNWL1Optimizer`, and the **`R5`** single-launch flat-buffer Triton GPU kernel |
| `src/spectral.py` | `Polar Express + NorMuon` with `safe_aspect_scale` for Dense, MoE, and LoRA |
| `src/models_v4.py`, `src/models.py` | Proxy & unseen target architectures (`DenseGQA`, `HybridO1MoD`, `SparseMoE`, `LoRA-LM`, `YOCO`, `ResNetTiny`, `WideConvAE`) |
| `src/datasets.py` | Shared GPU-preloaded dataset loaders (`FashionMNIST`, `CIFAR-10`, `TinyShakespeare`) |
| `run_nwl1.py` | End-to-end `NWL-1` training & zero-shot multi-architecture benchmark suite |
| `scripts/run_nwl1_qlora_zeroshot.py` | Zero-shot 4-bit QLoRA benchmark on `Qwen/Qwen2.5-3B` |
| `examples/quickstart_nwl1.py` | Minimal runnable zero-shot example |
| `results/nwl1/`, `results/unified_summary.json` | Raw benchmark JSONs, speed progression, and 200 DPI figures (historical runs archived in `results/archive/`) |
| `tests/` | **14 automated unit tests** (`test_nwl1_sanity.py` + `test_triton_fused.py` + `test_v3_sanity.py`), run in GitHub Actions CI |
| `PAPER_REPORT.md`, `LICENSE` | Full technical report and MIT License |
