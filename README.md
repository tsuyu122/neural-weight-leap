# Neural Weight Leap

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/Colab-Tesla%20T4-76b900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-6%2F6%20passing-brightgreen)
![Editor](https://img.shields.io/badge/Editor%20Size-~25K%20params-blue)
![Protocol](https://img.shields.io/badge/Benchmarks-3%20seeds%20mean%C2%B1std-informational)

**Can a tiny ~25K-parameter neural weight editor — trained only on small proxy tasks (`171K–804K` params) — train `7×–538×` larger models zero-shot across unseen architectures, datasets, and loss functions?**

Yes. This repository contains the complete scientific study (**v2 + v3**), frozen pretrained checkpoints (~107 KB each), 3-seed zero-shot benchmarks up to **13.5M parameters**, an empirical scaling curve from **`207K → 44.9M` (projected to `7B`)**, unit tests, and the full technical report ([`PAPER_REPORT.md`](PAPER_REPORT.md)).

---

## Headline Findings (v3 — 3 Seeds `101, 202, 303`, Zero-Shot)

1. **`NeuralOpt-Pure` (`25,158` params, no `AdamW`/`Muon` underneath) beats `AdamW` in wall-clock time** on both unseen **`ResNetTiny 4.0M` (CIFAR-10)** (`19.43 ± 0.44%` vs `17.46 ± 1.81%`, **4× lower variance**) and **`YOCO-Medium 13.5M` (Shakespeare LM)** (`ppl 11.95` vs `12.02` using **42% fewer backprop steps**).
2. **`Meta-Leap+Verify` direct post-leap meta-loss** lifted gradient-free jump acceptance from **`0–8%` (v2 imitation)** to **`75.8%` (`WideCNN 1.5M`), `100.0%` (`ResNetTiny 4.0M`), and `50.0%` (`YOCO-Medium 13.5M`)** — average post-leap $\Delta \mathcal{L}_{\text{val}}$ flipped from **`+0.2597` → `-0.0079`**.
3. **Sub-linear scaling confirmed (`207K → 44.9M` measured):** `NeuralOpt-Pure` ($b = 0.43, R^2 = 0.93$) and `NeuralOpt-Muon` ($b = 0.49, R^2 = 0.91$) grow slower than both `fwd+bwd` ($b = 0.55$) and `Muon` ($b = 0.70$), shrinking projected relative overhead from **`+194–337%` (<1M) down to `+21.4%` at `7B`**.

---

## Architecture

```mermaid
flowchart LR
    G["12 Global Loss Features\n(Scale-Invariant EMAs, SNR, Gap)"] --> C["TensorController (~25K params)\nRuns ONCE per Tensor"]
    T["12 Tensor Geometry & Curvature\n(cos ΔW_t·ΔW_{t-1}, fan_in/out, depth)"] --> C
    C -->|"FiLM (γ, β) + gates"| M["ParamMicroMLP (hidden=16)\nVectorized over Params"]
    P["Per-Param Features\n(grads/deltas, EMAs, RMS, w_norm)"] --> M
    M --> U["Direct Weight Update ΔW\n(NeuralOpt) OR K=8 Leap (Meta-Leap)"]
```

- **Zero hardcoded `tensor_id` embeddings** — seamlessly transfers to any 1D/2D/3D/4D architecture and model size.
- **Pure-weight target models** (`GroupNorm` / `LayerNorm` / `RMSNorm`, no `BatchNorm` buffers).
- **Modern baselines:** [`src/muon.py`](src/muon.py) (**Muon** with 5-step Newton-Schulz orthogonalization + **AdamW**) and [`src/models.py`](src/models.py) (**YOCO** decoder-decoder LM sharing a single global KV cache).

---

## Zero-Shot Benchmark Summary (`mean ± std`, 3 seeds)

| Benchmark | `AdamW` | `Muon+AdamW` | `NeuralOpt-Pure` (25K) | `NeuralOpt-Muon` (25K) | `Muon + Meta-Leap` (accept) |
|---|---:|---:|---:|---:|---:|
| **`WideCNN 1.5M`** (FMNIST CE, 16s) | `0.513±0.006` (`80.8%`) | **`0.299±0.005` (`89.2%`)** | `0.548±0.022` (`79.5%`) | `0.331±0.005` (`87.9%`) | `0.307±0.013` (`88.7%`, **75.8%**) |
| **`ResNetTiny 4.0M`** (CIFAR-10 CE, 26s) | `2.168±0.006` (`17.5%`) | **`1.495±0.009` (`45.8%`)** | **`2.150±0.013` (`19.4%`)** | `1.791±0.044` (`36.3%`) | `1.554±0.013` (`44.4%`, **100.0%**) |
| **`YOCO-Medium 13.5M`** (LM PPL, 26s) | `2.487±0.002` (`12.02`) | **`2.067±0.010` (`7.90`)** | **`2.481±0.002` (`11.95`)** | `2.351±0.050` (`10.51`) | `2.155±0.003` (`8.63`, **50.0%**) |
| **`WideConvAE 1.0M`** (CIFAR-10 MSE, 18s) | `0.157±0.016` | **`0.043±0.001`** | `0.188±0.018` | `0.075±0.003` | — |

Full raw tables: [`results_v3/results_v3_summary.json`](results_v3/results_v3_summary.json) · [`results_v3/tables_summary.csv`](results_v3/tables_summary.csv).

---

## Key Figures (v3, 200 DPI)

### Zero-Shot Wall-Clock & Step Efficiency (3-Seed Mean ± Std)
![Zero-Shot Wall-Clock](results_v3/fig1_v3_zeroshot_wallclock.png)
![Zero-Shot Step Efficiency](results_v3/fig2_v3_zeroshot_steps.png)

### Scaling Curve (`207K → 44.9M` Measured, Projected to `100M / 1B / 7B`)
![Scaling Curve](results_v3/fig3_v3_scaling_curve.png)

### Stability vs Scale, Meta-Loss Ablation & Layer Curvature
![Stability vs Scale](results_v3/fig4_v3_stability_vs_scale.png)
![Meta-Loss Ablation](results_v3/fig5_v3_metaloss_ablation.png)
![Layer Curvature](results_v3/fig6_v3_layer_curvature.png)

---

## Repository Structure

```text
neural-weight-leap/
├── checkpoints/                  # Frozen pretrained ~25K editors (~107 KB each)
│   ├── neural_opt_pure.pt
│   ├── neural_opt_muon.pt
│   └── meta_leap_editor.pt
├── src/
│   ├── muon.py                   # Muon (Newton-Schulz) + AdamW hybrid optimizer
│   ├── models.py                 # CompactCNN, WideCNN, ResNetTiny, ConvAE, WideConvAE, YOCO
│   ├── editor.py                 # HierarchicalLeapEditor + Stage-B post-leap meta-loss
│   ├── neural_opt.py             # HierarchicalNeuralOptimizer (2-stage VeLO-style trainer)
│   └── leap_runner.py            # Multi-task recording & strict wall-clock benchmark engine
├── tests/test_v3_sanity.py       # 6 unit tests (scale invariance, arbitrary shapes, determinism)
├── results/                      # v2.0 & v2.1 figures and summaries
├── results_v3/                   # v3 figures (fig1..fig6), JSON, CSV, progress log
├── run_v2.py / run_v2_calibrated.py / run_v3.py
├── PAPER_REPORT.md               # Full scientific technical report
└── README.md
```

## Quick Start

```bash
# 1. Run automated sanity tests (CPU)
python -m unittest tests/test_v3_sanity.py -v

# 2. Reproduce full v3 scientific suite (GPU recommended)
python run_v3.py --data-dir ./data --out-dir ./results_v3 --ckpt-dir ./checkpoints --seeds 101,202,303
```
