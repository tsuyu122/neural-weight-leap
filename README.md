# Neural Weight Leap (`v1 → v3` + **`NWL-1`**)

Compact learned optimizer modulators (**`25K`** parameters in v3; **`102,276`** parameters / `411 KB`
in **`NWL-1`**) that combine a global/per-tensor controller with a FiLM-modulated Micro-MLP to
modulate and refine `Adam`, `Muon`, and `Polar-Express NorMuon` updates across unseen architectures
and scales — without per-architecture tensor IDs.

Each editor is trained **only on tiny proxy models (`171K` to `1.3M` parameters)** and then applied
**frozen, zero-shot** to much larger unseen models: Dense (`YOCO-Medium 13.5M`), Sparse MoE
(`SparseMoE-Large 14.4M`, 8 experts Top-2), Vision (`ResNetTiny 4.0M`), MSE (`WideConvAE 1.0M`),
and 4-bit QLoRA fine-tuning of **`Qwen/Qwen2.5-3B` (`3.09B` base, `29.9M` LoRA params)**.
This repository holds all code, frozen checkpoints, unified raw results, and the
[technical report](PAPER_REPORT.md).

## Latest: `NWL-1` (`102,276` params, `411 KB`)

`NWL-1` upgrades the v3 design with:
- **Level 1 (`GlobalGRU`, `32d`):** `O(1)` recurrent state over scale-invariant loss/PPL/SNR and leap history.
- **Level 2 (Fermion-inspired `Cross-Layer Tensor Attention` + `TensorGRU`, `80d`):** runs **once batched** across all layers (`< 0.3 ms`), coordinating cross-layer scales and reading `grad_zero_frac` (auto-detects Sparse MoE experts) and `is_low_rank` / `log_aspect_clamped` (auto-detects LoRA adapters & routers).
- **Level 3 (`ParamMicroMLP`, `h=12`, FiLM + `Polar-Express NorMuon`):** minimax optimal 5-step polar orthogonalization + neuron-wise adaptive normalization + safe aspect clamping (`1.0` for thin low-rank matrices, `≤ 2.0` otherwise).
- **6-Architecture Proxy Training Soup (`171K–600K`):** `DenseGQA`, `HybridO1MoD` (Gated-Conv1D + MLA + MoD), `SparseMoE`, `LoRA-LM (rank=16)`, `CompactCNN`, and `ConvAE-MSE`.

### Zero-Shot Multi-Architecture Results (`NWL-1`, 2 seeds, Tesla T4)

| Unseen Target Model | Steps | `AdamW` | `NorMuon (PolarExp)` | **`NWL-1 (102K)`** | Key Outcome |
|---|---:|---:|---:|---:|---|
| `YOCO-Medium 13.5M` (Dense LM, val loss / ppl) | 120 | `2.433` (`11.39`) | `2.068` (`7.91`) | **`1.954` (`7.06`)** | **Beats both AdamW (-4.33 ppl) & NorMuon (-0.85 ppl)** |
| `SparseMoE-Large 14.4M` (8 exp Top-2, loss / ppl) | 100 | `2.496` (`12.14`) | `2.311` (`10.08`) | **`2.179` (`8.84`)** | **Beats both AdamW (-3.30 ppl) & NorMuon (-1.24 ppl)** |
| `ResNetTiny 4.0M` (CIFAR-10, loss / acc) | 120 | `1.991` (`23.69%`) | **`1.323` (`51.95%`)** | `1.432` (`47.42%`) | **2.0× higher accuracy than AdamW** |
| `WideConvAE 1.0M` (CIFAR-10 RGB denoising, MSE) | 120 | `0.2110` | **`0.0533`** | `0.0739` | **2.85× lower MSE than AdamW** |

![NWL-1 Zero-Shot Multi-Architecture Benchmarks](results/v4_nwl1/fig_nwl1_zeroshot_suite.png)

### Zero-Shot `Qwen2.5-3B` 4-bit QLoRA (`29.93M` LoRA params, unseen *Alice in Wonderland*, 50 steps)

| Method | Time (`ms/step`) | Val Loss (`start → end`) | Val Perplexity (`start → end`) | Notes |
|---|---:|---:|---:|---|
| **`NorMuon (PolarExp, LoRA-safe)`** | `82.8 s` (`1656 ms`) | **`2.624 → 1.932`** | **`13.80 → 6.90`** | **Safe aspect fix eliminates v3 Muon divergence and beats AdamW!** |
| `AdamW (lr=2e-4, standard)` | `42.2 s` (`844 ms`) | `2.624 → 1.952` | `13.80 → 7.04` | Fastest wall-clock baseline |
| `AdamW (lr=1e-3)` | `43.3 s` (`867 ms`) | `2.624 → 1.955` | `13.80 → 7.06` | — |
| **`NWL-1 (102K, 0.2×)`** | `125.6 s` (`2513 ms`) | **`2.624 → 1.955`** | **`13.80 → 7.06`** | Matches `AdamW` zero-shot (`30,200×` base scale transfer) |
| `NWL-1 (102K, raw 1.0×)` | `136.6 s` (`2732 ms`) | `2.624 → 7.373` *(diverged)* | `13.80 → 1592.8` | Pretraining spectral `lr_2d ≈ 0.018` overshoots LoRA without `0.2×` scale |
| `NWL-1 + BinSearch Leap (raw)` | `137.2 s` (`2745 ms`) | `2.624 → 8.833` *(diverged)* | `13.80 → 6853.5` | Same `1.0×` scale overshoot (`0/6` leaps accepted) |

![NWL-1 Zero-Shot Qwen2.5-3B QLoRA](results/v4_nwl1/fig_nwl1_qwen3b_qlora.png)

### Curved Sparse Leap-of-Faith (`NWL-1.1`, `102,357` params) & Zero-Recompile `torch.compile`

Replacing linear `dw_ema` leaps + `sigmoid` confidence with a **learned sparse gate (`ReLU(tanh(z))`)**, **zig-zag-cancelling slow velocity (`v_slow`, `β=0.94`) + learned acceleration mix**, `14–20`-step Stage-C rollouts, and **0-D GPU tensor `shape_scales_t`** (eliminating Dynamo's 8-recompile fallback!):

| Target Model | `NWL-1` linear leap acceptance | **`NWL-1.1` curved sparse leap acceptance** | Mean accepted `α` | Speed (`ms/step`) |
|---|---:|---:|---:|---:|
| **`YOCO-Medium 13.5M`** (Dense LM) | `0.0%` | **`85.7%`** (`12/14`: `7×1.0, 3×0.5, 2×0.25`) | **`0.75`** | **`268.1 ms`** *(down from `336.4 ms`, -20.3%!)* |
| **`SparseMoE-Large 14.4M`** (8 experts Top-2) | `9.1%` (`α=0.125`) | **`90.9%`** (`10/11`: `5×1.0, 5×0.5`) | **`0.75`** | **`556.9 ms`** *(down from `581.6 ms`)* |
| **`Qwen2.5-3B` 4-bit QLoRA** (`29.9M`, `0.2×`) | `0/6` *(at raw `1.0×`)* | `ppl 13.80 → 7.06` (`loss 1.954`, stable at `0.2×`) | — | `2676 ms` *(raw `1.0×` improved 14×: `ppl 1592.8 → 114.7`, `5/6` leaps accepted)* |

*(Note: in `results_nwl1_qwen3b_qlora.json`, `NWL-1 (0.2×)` also reached a best intermediate `val_loss = 1.885` / **`ppl 6.59`** at step 40 — lower than all baselines — before oscillating to `7.06` at step 50.)*

### Runtime Speed Progression (Tesla T4)

Exact `ms/step` progression logged in [`results/v4_nwl1/speed_progression.json`](results/v4_nwl1/speed_progression.json) to guide future kernel fusion work:

![Runtime Speed Progression](results/v4_nwl1/fig_speed_progression.png)

*(Bottleneck diagnosis: `torch.compile` hit `config.recompile_limit (8)` due to 0/1 shape specialization across 180–252 heterogeneous MoE/LoRA tensors, falling back to eager. Next optimization target: a single contiguous flat parameter buffer + custom `@triton.jit` kernel.)*

---

## v3 Results (`25K`-param `NeuralOpt` & `Meta-Leap`)

Best validation loss reached, as mean ± standard deviation over 3 seeds, on a Tesla T4. Every method
gets the same training time.

| Model and task | Time | AdamW | Muon+AdamW | NeuralOpt-Pure | NeuralOpt-Muon | Muon + Meta-Leap |
|---|---:|---:|---:|---:|---:|---:|
| WideCNN 1.5M, FashionMNIST (loss) | 16 s | 0.513 ± 0.006 | **0.299 ± 0.005** | 0.548 ± 0.022 | 0.331 ± 0.005 | 0.307 ± 0.013 |
| ResNetTiny 4.0M, CIFAR-10 (loss) | 26 s | 2.168 ± 0.006 | **1.495 ± 0.009** | 2.150 ± 0.013 | 1.791 ± 0.044 | 1.554 ± 0.013 |
| YOCO-Medium 13.5M, TinyShakespeare (loss) | 26 s | 2.487 ± 0.002 | **2.067 ± 0.010** | 2.481 ± 0.002 | 2.351 ± 0.050 | 2.155 ± 0.003 |
| WideConvAE 1.0M, CIFAR-10 denoising (MSE) | 18 s | 0.157 ± 0.016 | **0.043 ± 0.001** | 0.188 ± 0.018 | 0.075 ± 0.003 | not run |

Lower is better; the best result of each row is in bold.

- **NeuralOpt-Pure** ends slightly ahead of AdamW on ResNetTiny and YOCO-Medium, and behind it on
  WideCNN and WideConvAE.
- **NeuralOpt-Muon** ends ahead of AdamW on all four.
- **Muon+AdamW** has the best result on all four.
- **Meta-Leap** jumps were accepted 75.8% of the time on WideCNN, 100% on ResNetTiny and 50% on
  YOCO-Medium.

Accuracy, perplexity and step counts are in the [report](PAPER_REPORT.md), and the unified raw data across all three experimental stages in [`results/unified_summary.json`](results/unified_summary.json) (with main tables in [`results/v3_scientific_proof/tables_summary.csv`](results/v3_scientific_proof/tables_summary.csv)).

![Validation loss against training time for each method](results/v3_scientific_proof/fig1_v3_zeroshot_wallclock.png)

*Validation loss against training time, 3 seeds.*

## Zero-Shot Transfer to a 3B LLM (`Qwen2.5-3B`, 4-bit QLoRA)

To test extreme scale transfer without any retraining, we took the same frozen 25K-parameter
`NeuralOpt-Pure` checkpoint (`107 KB`, trained only on `171K–804K` models) and used it directly to
fine-tune **`Qwen/Qwen2.5-3B` (3.09B parameters, `123,000×` larger)** via 4-bit NF4 QLoRA (`29.93M`
trainable LoRA parameters) on an unseen text (*Alice in Wonderland*, 50 steps, Tesla T4):

| Method | Time (`ms/step`) | Val Loss (`start → best`) | Val Perplexity (`start → best`) |
|---|---:|---:|---:|
| `AdamW (lr=1e-3)` | `40.1 s` (`801 ms`) | `2.624 → 1.907` | `13.80 → 6.73` |
| `AdamW (lr=2e-4, standard)` | `37.6 s` (`752 ms`) | `2.624 → 1.953` | `13.80 → 7.05` |
| **`NeuralOpt-Pure (RAW 1.0×, 25K)`** | `115.0 s` (`2301 ms`) | **`2.624 → 1.997`** | **`13.80 → 7.36`** |
| `NeuralOpt-Pure (0.1× LoRA)` | `115.7 s` (`2314 ms`) | `2.624 → 2.030` | `13.80 → 7.61` |
| `Muon+AdamW (lr=5e-3)` | `78.2 s` (`1565 ms`) | `2.624 → 2.624` *(diverged)* | `13.80 → 13.80` |
| `NeuralOpt-Muon (0.1× LoRA)` | `164.2 s` (`3284 ms`) | `2.624 → 2.624` *(diverged)* | `13.80 → 13.80` |

- `NeuralOpt-Pure` worked out of the box with **zero learning-rate tuning** (`RAW 1.0×` beat `0.1×`)
  and landed within `0.04` loss of standard `AdamW (lr=2e-4)`.
- Both Muon variants diverged on thin `rank=16` LoRA matrices (`3072 × 16`) because Muon's
  aspect-ratio scaling $\sqrt{\text{rows}/\text{cols}} \approx 13.8\times$ overshoots low-rank adapters.

![Zero-shot Qwen2.5-3B QLoRA fine-tuning](results/v3_scientific_proof/fig_qwen3b_qlora_zeroshot.png)

## Experimental Progression (v1 → v2 → v3)

All results from the three iterations of this project are unified under [`results/`](results/):

| Stage | Folder | What was tested | Key result |
|---|---|---|---|
| **v1** | [`results/v1_trajectory_editor/`](results/v1_trajectory_editor/) | Single-step weight editor (`213K` params) on `CompactCNN` (`207K`), cold/mid/half-trajectory tests, `loss/ppl` ablation, 90% gradient-free coasting | Adding `loss/ppl` cut open-loop drift by **3.5×**; 90% gradient-free coasting beat `Real-Only` and `ConstMom` on unseen seed `999` (`+1.29%` acc) |
| **v2** | [`results/v2_imitation_leap/`](results/v2_imitation_leap/) | Hierarchical `25K`-param editor (`0` hardcoded tensor IDs) trained by delta imitation only (`K=8` leaps), scaled to `1.5M–13.5M` with Muon & YOCO | Confirmed `<2%` editor overhead at `13.5M`, but imitation-only leaps overshot steep valleys (`0–8%` acceptance) |
| **v3** | [`results/v3_scientific_proof/`](results/v3_scientific_proof/) | Direct `val_loss` meta-training (`functional_call`) for `NeuralOpt-Pure`, `NeuralOpt-Muon`, and `Meta-Leap`, 3 seeds + `207K → 44.9M` scaling measurements | `Meta-Leap` acceptance jumped to **50–100%**; `NeuralOpt-Pure` beat `AdamW` in wall-clock time on `ResNetTiny 4.0M` and `YOCO-Medium 13.5M` |
| **v4 (`NWL-1`)** | [`results/v4_nwl1/`](results/v4_nwl1/) | `NWL-1` (`102,276` params): Global GRU + Cross-Layer Tensor Attention + `Polar-Express NorMuon` + 6-arch soup (Dense, Hybrid O(1)+MLA+MoD, Sparse MoE, LoRA, Vision, MSE) + Binary-Search Leap | Beat **both** `AdamW` and `NorMuon` zero-shot on `YOCO-Medium 13.5M` (`ppl 7.06`) and `SparseMoE-Large 14.4M` (`ppl 8.84`); `NorMuon (LoRA-safe)` beat `AdamW` on `Qwen2.5-3B` QLoRA (`ppl 6.90`) |

## How it works (`NWL-1` Architecture)

```mermaid
flowchart LR
    G["Global loss/PPL/leap stream<br/>(14 features)"] --> GG["GlobalGRU (32d)<br/>O(1) state"]
    T["All tensor stats: geometry, curvature,<br/>grad_zero_frac, is_low_rank (16 features)"] --> CLA["Cross-Layer Tensor Attention (80d)<br/>+ TensorGRU (runs ONCE batched)"]
    GG --> CLA
    CLA -->|"FiLM + step/wd/leap gates"| M["Fused Micro-MLP (h=12)<br/>+ Polar-Express NorMuon"]
    P["Gradients, moments, weights"] --> M
    M --> U["Weight update & Curved Binary-Search Leap"]
```

A controller looks at each weight tensor as a whole, and a very small MLP then computes the update of
each parameter in it. Nothing depends on a specific architecture, so the same checkpoint works on
other models.

There are two ways of using it:

- **NeuralOpt** replaces the optimizer from the first step. The *Pure* and *Muon* variants are two
  separately trained checkpoints.
- **Meta-Leap** runs alongside Muon. Now and then it predicts where the weights would be 8 steps
  ahead and jumps there without computing gradients. The jump is kept only if the loss goes down.

### Terms

| Term | Meaning |
|---|---|
| Muon | An optimizer that orthogonalizes the update of each weight matrix. Used here with AdamW for the other weights. |
| YOCO | "You Only Cache Once", a language model design whose layers share one key-value cache. |
| FiLM | A way for one network to steer another by scaling and shifting its activations. |
| Accepted jump | A Meta-Leap jump that lowered the loss and was kept. |

## Limitations & Methodological Notes

- **Residual modulator, not from-scratch update rule:** `NeuralOpt-Pure`, `NeuralOpt-Muon`, and
  `NWL-1` modulate `Adam`, `Muon`, or `Polar-Express NorMuon` base directions with a learned
  per-tensor step/decay controller and a `0.25×` residual Micro-MLP correction.
- **Wall-clock speed:** Although `NWL-1` beats `AdamW` and `NorMuon` in sample efficiency
  (per-step loss/PPL on `YOCO-Medium 13.5M` and `SparseMoE-Large 14.4M`), it is still `2–3×` slower
  per step than `NorMuon`/`AdamW` in wall-clock time because `torch.compile` hit its 8-recompile
  limit across heterogeneous tensor shapes. A true flat-buffer `@triton.jit` kernel is needed for
  wall-clock wins.
- **Short horizons & unscheduled baselines:** Most runs are 50–120 steps (or 16–26 s in v3). Longer
  training (1,000+ steps) against tuned `AdamW`/`NorMuon` with warmup and cosine LR schedules
  remains future work.
- **Binary-Search Leap-of-Faith:** When `NWL-1` already operates near the edge of stability, simple
  velocity extrapolation had low acceptance (`0%` on `YOCO-Medium`, `9.1%` at `alpha=0.125` on
  `SparseMoE-Large`), though reversible rollback prevented divergence.
- **v3 scaling extrapolation & Stage B:** The v3 `7B` projection mixed different architectures and
  batch sizes (`R² = 0.75` for `fwd+bwd`) and should be treated as a rough trend only. v3 Stage B
  also used fixed curvature placeholders and shared probe batches (both fixed in `NWL-1`).
- Everything was measured on a single Tesla T4.

## Running it

Python 3 with PyTorch 2, torchvision, NumPy and Matplotlib:

```bash
pip install -r requirements.txt
# Optional for Qwen2.5-3B 4-bit QLoRA scripts:
pip install -r requirements-qlora.txt
```

Run all 12 unit tests and the zero-shot quickstart examples (all work on a CPU):

```bash
python -m unittest tests/test_v3_sanity.py tests/test_nwl1_sanity.py -v
python examples/quickstart_nwl1.py
python examples/quickstart_zeroshot.py
```

Train `NWL-1` and run the zero-shot multi-architecture benchmark suite:

```bash
python run_nwl1.py
```

Run the `Qwen/Qwen2.5-3B` 4-bit QLoRA zero-shot benchmark (GPU required):

```bash
python scripts/run_nwl1_qlora_zeroshot.py
```

Run the legacy v3 experiment:

```bash
python run_v3.py --data-dir ./data --out-dir ./out --ckpt-dir ./out/checkpoints --seeds 101,202,303
```

## Files

| Path | Content |
|---|---|
| `src/nwl1.py` | **`NWL-1` (`102K` params):** Global GRU + Cross-Layer Tensor Attention + Fused Micro-MLP + Curved Binary-Search Leap |
| `src/spectral.py` | **Polar Express + NorMuon** with `safe_aspect_scale` for Dense, MoE, and thin LoRA matrices |
| `src/models_v4.py` | Multi-architecture proxy & eval models (`DenseGQA`, `HybridO1MoD`, `SparseMoE`, `SparseMoE-Large 14.4M`, `LoRA-LM`) |
| `src/neural_opt.py`, `src/editor.py` | v3 `NeuralOpt` (`25K` params) and `Meta-Leap` |
| `src/datasets.py`, `src/leap_runner.py` | Shared GPU-preloaded dataset loaders and wall-clock benchmark engine |
| `src/muon.py`, `src/models.py` | Muon optimizer and v3 target architectures (`CompactCNN`, `WideCNN`, `ResNetTiny`, `WideConvAE`, `YOCO`) |
| `run_nwl1.py`, `run_v3.py` | Main reproducible experiment scripts for `NWL-1` (v4) and v3 |
| `scripts/run_nwl1_qlora_zeroshot.py`, `scripts/run_llm_qlora_zeroshot.py` | Zero-shot 4-bit QLoRA fine-tuning benchmarks on `Qwen/Qwen2.5-3B` |
| `examples/quickstart_nwl1.py`, `examples/quickstart_zeroshot.py` | Minimal CPU/GPU scripts loading frozen checkpoints zero-shot |
| `checkpoints/` | Frozen checkpoints: `nwl1.pt` (`411 KB`, `102K` params) and three v3 checkpoints (`~107 KB` each) |
| `results/` | Unified results across `v1_trajectory_editor/`, `v2_imitation_leap/`, `v3_scientific_proof/`, `v4_nwl1/`, and `unified_summary.json` |
| `tests/` | **12 unit tests** (`test_v3_sanity.py` + `test_nwl1_sanity.py`), run in GitHub Actions CI |
| `requirements.txt`, `requirements-qlora.txt` | Core PyTorch dependencies and optional QLoRA dependencies |
| `PAPER_REPORT.md`, `LICENSE` | Full technical report and MIT License |
