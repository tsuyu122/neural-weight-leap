# Technical Report: Task-Agnostic Hierarchical Neural Weight Editors (`Neural Weight Leap`)

**Author:** `tsuyu122`  
**Repository:** `tsuyu122/neural-weight-leap`  
**Hardware:** Google Colab `Tesla T4` (15.64 GB VRAM, `bf16=True` emulation via PyTorch AMP)  
**Statistical Protocol:** 3 independent random seeds (`101, 202, 303`) reported as `mean ± std`.

---

## Abstract

Can a tiny neural network — **~25,000 parameters**, trained solely on small proxy tasks (`171k–804k` parameters) — act as a universal **weight editor** that trains **7×–538× larger models** zero-shot across unseen architectures, unseen datasets, and unseen loss functions? We evaluate two complementary paradigms built on the same scale-invariant, architecture-agnostic two-level hierarchy (a per-tensor `TensorController` modulating a `hidden=16` per-parameter `ParamMicroMLP` via FiLM):

1. **`HierarchicalNeuralOptimizer` (`NeuralOpt-Pure`, `25,158` params; `NeuralOpt-Muon`, `25,174` params):** replaces `AdamW`/`Muon` entirely from `step 0`, trained in two stages (online multi-task imitation followed by differentiable 3-step unrolled meta-training directly on validation loss via `torch.func.functional_call`).
2. **`Meta-Leap+Verify` (`25,075` params):** predicts gradient-free multi-step weight jumps ($\Delta W_{t \to t+8}$) fine-tuned directly on post-leap validation loss $\mathcal{L}_{\text{val}}(W_t + \Delta W_{\text{leap}}) - \mathcal{L}_{\text{val}}(W_t)$.

Across **four zero-shot scaled benchmarks** (`WideCNN 1.5M`, `ResNetTiny 4.0M` on unseen **CIFAR-10**, `YOCO-Medium 13.5M` LM, and `WideConvAE 1.0M` denoising **MSE** on unseen **CIFAR-10**), **`NeuralOpt-Pure` beats tuned `AdamW` in wall-clock time on both `ResNetTiny 4.0M` (`19.43%` vs `17.46%` acc, 4× lower seed variance) and `YOCO-Medium 13.5M` (`ppl 11.95` vs `12.02` using 42% fewer backprop steps)**. Adding **direct post-leap meta-loss** raises gradient-free jump acceptance from **`0–8%` (imitation training only)** to **`50.0%` (`YOCO-Medium 13.5M`), `75.8%` (`WideCNN 1.5M`), and `100.0%` (`ResNetTiny 4.0M`)**. Finally, our empirical scaling curve (`207k → 44.88M` parameters) confirms sub-linear editor growth (`slope b = 0.43–0.49`, $R^2 > 0.90$), projecting relative overhead shrinking from `+194–337%` at `<1M` down to **`+21.4%` at `7B` parameters** (uncompiled eager Python).

---

## 1. Related Work, Motivation & Experimental Progression (v1 → v2 → v3)

This project evolved across three structured stages, all archived under `results/`:

- **Stage 1 (`results/v1_trajectory_editor/`):** A parameter-wise weight editor (`213K` params) trained on step-by-step deltas of `CompactCNN` (`207K` params, FashionMNIST). Proved three foundational facts: (1) feeding `loss` and `perplexity` reduced open-loop drift by **3.5×** (`1.325` over 600 steps vs `2.077` over 400 steps without metrics, preserving `+18 pp` test accuracy); (2) a gradient-free editor trained only on the first half (`0..199`) fails to damp late-stage steps (`5.3×` worse drift), whereas the gradient-informed baseline generalizes seamlessly to `88.9%` acc; (3) in a **90% gradient-free coasting** regime (`23` real steps + `177` free editor steps) on unseen `seed=999`, the editor outperformed both `Real-Only` and naive `ConstMom` (`loss 0.7268` vs `0.7656`, `+1.29%` acc).
- **Stage 2 (`results/v2_imitation_leap/`):** Replaced the heavy per-parameter MLP with a `25K`-param two-level hierarchical architecture (`TensorController` + `ParamMicroMLP`, zero hardcoded tensor IDs) predicting `K=8` leaps alongside **Muon** and **YOCO** up to `13.5M` params. Confirmed `<2%` editor overhead at `13.5M`, but revealed that pure delta imitation (`cos ≈ 0.72`) leaves `~69%` orthogonal error, yielding only `0–8%` leap acceptance near the edge of stability.
- **Stage 3 (`results/v3_scientific_proof/`):** Introduced direct `val_loss` meta-training (`torch.func.functional_call`) for both `NeuralOpt` (full optimizer replacement) and `Meta-Leap`, evaluated over 3 seeds across 4 scaled targets plus a 6-point empirical scaling curve (`207K → 44.9M → 7B`).

This work synthesizes recent threads in optimization research:
- **VeLO (*Versatile Learned Optimizers*, Google Research):** hierarchical per-tensor controller modulating lightweight per-parameter MLPs for task-agnostic generalization.
- **NiNo / WNN (*Weight Nowcaster Networks*, 2024):** predicting multi-step future parameter states to bypass intermediate optimization steps.
- **Leap+Verify (2026):** speculative weight extrapolation bounded by observed trajectory deltas and gated by a cheap held-out forward-pass verification step.
- **Muon (*MomentUm Orthogonalized by Newton-Schulz*):** polar orthogonalization of hidden matrix momentum paired with `AdamW` on 1D/embedding/head weights.
- **YOCO (*You Only Cache Once*):** modern decoder-decoder LM sharing a single global KV cache across cross-decoder blocks.

---

## 2. Methodology

### 2.1 Pure-Weight Architectures (No `BatchNorm`)
All target models use `GroupNorm`, `LayerNorm`, or `RMSNorm` so validation loss is strictly a function of trainable weights $W$ (no hidden running-stat buffer drift under direct weight editing):

| Role | Architecture | Dataset / Objective | Parameters |
|---|---|---|---:|
| Proxy Train | `CompactCNN` | FashionMNIST (Cross-Entropy) | `206,858` |
| Proxy Train | `ConvAutoencoder` | FashionMNIST Denoising (**MSE**) | `171,329` |
| Proxy Train | `Mini-YOCO LM` | TinyShakespeare (Byte LM, CE + PPL) | `804,096` |
| Zero-Shot Test | `WideConvAE` | **CIFAR-10** RGB Denoising (**MSE**, unseen) | `~1.0M` |
| Zero-Shot Test | `WideCNN` | FashionMNIST (CE, 7.3× larger) | `1,520,394` |
| Zero-Shot Test | `ResNetTiny` | **CIFAR-10** (CE, unseen dataset & arch, 19.5×) | `4,023,626` |
| Zero-Shot Test | `YOCO-Medium LM` | TinyShakespeare (CE + PPL, **65×** vs CNN) | `13,548,288` |
| Scaling Probe | `YOCO-Large` | Synthetic LM (`dim=576, 6+6 layers`) | `44,878,464` |

### 2.2 Scale-Invariant & Architecture-Agnostic Features
Zero hardcoded `tensor_id` embeddings are used. All inputs are strictly scale-invariant (verified by unit test under `1000×` loss scaling):
- **Global Context (`12` features):** short/long EMA loss ratios, relative loss velocity & acceleration, loss SNR, `log1p(loss)`, relative gap-to-best, recent leap acceptance rate, early-step indicator, leap horizon $K/10$, and `log10(‖ΔW‖/‖W‖)`.
- **Tensor Geometry & Curvature (`12` features):** `log10(w_rms)`, `log10(dw_rms/g_rms)`, update-to-weight ratio, consecutive cosine $\cos(\Delta W_t, \Delta W_{t-1})$, EMA cosine $\cos(\Delta W_t, \Delta W_{\text{ema}})$, peak kurtosis `log1p(max/rms)`, `ndim/4`, `is_bias`, `is_norm`, `log10(fan_in)`, `log10(fan_out)`, and relative depth $d \in [0, 1]$.

### 2.3 Two-Stage Training (Small Proxy Models Only)
- **Stage A (Imitation Warm-Start):** aligns the `HierarchicalNeuralOptimizer` online with `Muon+AdamW` (reaching `cos = 1.0000` in 120 iters) and pre-trains `Meta-Leap` on multi-task `K=8` trajectories (`cos = 0.784`).
- **Stage B (Direct Meta-Loss via `torch.func.functional_call`):**
  - `NeuralOpt-Pure` / `NeuralOpt-Muon`: differentiable 3-step unroll directly minimizing $\Delta \mathcal{L}_{\text{val}} = \mathcal{L}_{\text{val}}(W_{t+3}) - \mathcal{L}_{\text{val}}(W_t)$ (`NeuralOpt-Pure`: `-0.1789 → -0.4577`; `NeuralOpt-Muon`: `-0.8655 → -1.0776`).
  - `Meta-Leap`: post-leap meta-loss directly penalizing orthogonal errors that climb high-curvature Hessian walls:
    $$\mathcal{L}_{\text{meta}} = \mathcal{L}_{\text{val}}(W_t + \Delta W_{\text{leap}}) - \mathcal{L}_{\text{val}}(W_t) + \lambda \|\hat{y}\|^2$$
    Average post-leap $\Delta \mathcal{L}_{\text{val}}$ improved from **`+0.2597` (first 10 iters)** to **`-0.0079` (last 10 iters)**.

---

## 3. Zero-Shot Multi-Seed Results (`mean ± std`, 3 seeds)

### 3.1 `WideCNN 1.5M` (FashionMNIST CE — 7.3× larger, `16.0s` budget)
| Method | Best Val Loss | Best PPL | Best Val Acc | Real Steps | Leap Accept |
|---|---:|---:|---:|---:|---:|
| `AdamW` | `0.5125 ± 0.0063` | `1.670` | `80.83 ± 0.43%` | `107.0` | — |
| `Muon+AdamW` | **`0.2985 ± 0.0049`** | **`1.348`** | **`89.16 ± 0.19%`** | `103.0` | — |
| `NeuralOpt-Pure` (25k) | `0.5482 ± 0.0216` | `1.731` | `79.49 ± 0.89%` | `74.3` | — |
| `NeuralOpt-Muon` (25k) | `0.3314 ± 0.0049` | `1.393` | **`87.89 ± 0.15%`** | `72.0` | — |
| `Muon + Meta-Leap` | **`0.3066 ± 0.0126`** | **`1.359`** | **`88.71 ± 0.42%`** | `89.0` | **`75.8%`** |

### 3.2 `ResNetTiny 4.0M` (**CIFAR-10 CE — Unseen Dataset & Arch, `26.0s` budget**)
| Method | Best Val Loss | Best PPL | Best Val Acc | Real Steps | Leap Accept |
|---|---:|---:|---:|---:|---:|
| `AdamW` | `2.1684 ± 0.0063` | `8.745` | `17.46 ± 1.81%` | `30.0` | — |
| `Muon+AdamW` | **`1.4952 ± 0.0089`** | **`4.460`** | **`45.79 ± 1.32%`** | `30.0` | — |
| **`NeuralOpt-Pure` (25k)** | **`2.1502 ± 0.0133`** | **`8.588`** | **`19.43 ± 0.44%`** | **`25.7`** | — |
| `NeuralOpt-Muon` (25k) | `1.7911 ± 0.0442` | `6.002` | `36.25 ± 1.96%` | `25.0` | — |
| `Muon + Meta-Leap` | **`1.5540 ± 0.0129`** | **`4.731`** | **`44.42 ± 0.91%`** | `27.7` | **`100.0%`** |

> **Key Win:** `NeuralOpt-Pure` (`25,158` params, 160× smaller than `ResNetTiny`) **beats `AdamW` in wall-clock time** (`+1.97 pp` acc, **4.1× lower cross-seed variance**) using 14% fewer steps!

### 3.3 `YOCO-Medium 13.5M` (TinyShakespeare LM — **65× vs CNN, 538× vs Editor**, `26.0s` budget)
| Method | Best Val Loss | Best PPL | Real Steps | Leap Accept |
|---|---:|---:|---:|---:|
| `AdamW` | `2.4866 ± 0.0019` | `12.020` | `98.0` | — |
| `Muon+AdamW` | **`2.0666 ± 0.0098`** | **`7.899`** | `81.0` | — |
| **`NeuralOpt-Pure` (25k)** | **`2.4808 ± 0.0017`** | **`11.951`** | **`57.0`** | — |
| `NeuralOpt-Muon` (25k) | `2.3514 ± 0.0497` | `10.513` | `50.0` | — |
| `Muon + Meta-Leap` | **`2.1553 ± 0.0034`** | **`8.631`** | `68.0` | **`50.0%`** |

> **Key Win:** `NeuralOpt-Pure` **beats `AdamW` in both `val_loss` and wall-clock time** while cutting backprop steps by **41.8%** (`57.0` vs `98.0`)!

### 3.4 `WideConvAE 1.0M` (**CIFAR-10 RGB Denoising MSE — Unseen Dataset & Objective**, `18.0s` budget)
| Method | Best Val MSE | Best Exp(MSE) | Real Steps |
|---|---:|---:|---:|
| `AdamW` | `0.1568 ± 0.0162` | `1.170` | `136.0` |
| `Muon+AdamW` | **`0.0434 ± 0.0007`** | **`1.044`** | `132.0` |
| `NeuralOpt-Pure` (25k) | `0.1880 ± 0.0180` | `1.207` | `84.3` |
| `NeuralOpt-Muon` (25k) | **`0.0748 ± 0.0034`** | **`1.078`** | `81.7` |

### 3.5 Extreme Zero-Shot Scale Transfer: `Qwen/Qwen2.5-3B` (3.09B Params, 4-bit QLoRA)
Using the exact frozen `25,158`-parameter `neural_opt_pure.pt` (`107 KB`, **123,000× smaller** than the base LLM) with zero retraining and zero learning-rate tuning (`RAW 1.0×`), fine-tuning `29.93M` LoRA parameters (`rank=16`) on an unseen book (*Alice in Wonderland*, 50 steps, Tesla T4):
- `AdamW (lr=1e-3)`: `loss 2.6244 → 1.9068` (`ppl 13.80 → 6.73`, `801 ms/step`)
- `AdamW (lr=2e-4, standard)`: `loss 2.6244 → 1.9534` (`ppl 13.80 → 7.05`, `752 ms/step`)
- **`NeuralOpt-Pure (RAW 1.0×)`:** **`loss 2.6244 → 1.9966` (`ppl 13.80 → 7.36`, `2301 ms/step`)** — stable out-of-the-box within `0.043` loss of standard `AdamW (lr=2e-4)`.
- Both `Muon+AdamW` and `NeuralOpt-Muon` diverged on thin `3072 × 16` LoRA adapters due to Muon's $\sqrt{\text{rows}/\text{cols}} \approx 13.8\times$ aspect-ratio multiplier. Full data in `results/v3_scientific_proof/results_qwen3b_qlora.json`.

---

## 4. Scaling Curve (`207k → 44.88M` Measured) & Power-Law Projections (`100M / 1B / 7B`)

Log-log power-law fits $\log_{10}(t_{\text{ms}}) = b \log_{10}(P) + a$:
- `Target fwd+bwd`: $b = 0.5453$, $R^2 = 0.7504$
- `AdamW step`: $b = 0.6090$, $R^2 = 0.9238$
- `Muon+AdamW step`: $b = 0.7017$, $R^2 = 0.8728$
- **`NeuralOpt-Pure` (25k):** $b = \mathbf{0.4295}$, $R^2 = \mathbf{0.9321}$ *(sub-linear scaling!)*
- **`NeuralOpt-Muon` (25k):** $b = \mathbf{0.4928}$, $R^2 = \mathbf{0.9078}$ *(sub-linear scaling!)*

| Scale ($P$) | `fwd+bwd` (ms) | `AdamW` (ms) | `Muon` (ms) | `NeuralPure` (ms) | `NeuralMuon` (ms) | Overhead vs `Muon` |
|---|---:|---:|---:|---:|---:|---:|
| `0.21M` (measured) | `17.32` | `0.53` | `4.96` | `44.58` | `48.31` | `+194.5%` |
| `0.80M` (measured) | `14.78` | `0.93` | `15.17` | `77.91` | `115.97` | `+336.6%` |
| `1.52M` (measured) | `37.01` | `1.03` | `7.16` | `63.68` | `70.25` | `+142.9%` |
| `4.02M` (measured) | `220.03` | `1.41` | `18.23` | `143.71` | `210.34` | `+80.6%` |
| `13.55M` (measured) | `134.20` | `4.59` | `56.56` | `189.02` | `278.32` | `+116.3%` |
| `44.88M` (measured) | `201.40` | `15.04` | `265.18` | `486.02` | `775.91` | `+109.5%` |
| **`100M` (projected)** | `425.5` | `16.5` | `274.3` | `545.6` | `922.4` | **`+92.6%`** |
| **`1B` (projected)** | `1,493.5` | `67.1` | `1,380.1` | `1,466.9` | `2,868.8` | **`+51.8%`** |
| **`7B` (projected)** | `4,315.5` | `219.4` | `5,406.4` | `3,383.5` | `7,484.5` | **`+21.4%`** |

*(Note: measurements used uncompiled eager Python loops over parameter tensors on a T4. Fusing `ParamMicroMLP` via Triton or `torch.compile` would drastically lower the constant intercept $a$.)*

---

## 5. Layer Curvature Diagnostics & Honest Limitations

- **Why hierarchical per-tensor control matters (`fig6_v3_layer_curvature.png`):** across all four architectures, 1D norm/bias tensors exhibit high consecutive delta cosine similarity (`cos ≈ 0.70–0.91`), whereas 2D/4D conv and attention matrices oscillate (`cos ≈ 0.05–0.25`). A global uniform step multiplier cannot handle both regimes simultaneously.
- **Honest Limitations:**
  1. `NeuralOpt-Muon` has not yet beaten raw `Muon+AdamW` in **wall-clock seconds** on `0.2M–13.5M` targets solely due to eager Python per-tensor loop overhead (`+81%–195%`).
  2. Longer horizons (thousands of steps with cosine LR schedules and warmup) remain to be benchmarked against heavily tuned `AdamW`/`Muon`.
  3. The `7B` scaling figure is a power-law extrapolation from `0.21M–44.88M` measured on a single T4 GPU.
  4. `Meta-Leap+Verify` achieved dramatic acceptance gains (`75.8%`, `100.0%`, `50.0%`) and matched/beat `Muon+AdamW` per-step on `ResNetTiny 4.0M` (`fig2`), confirming theoretical viability once editor/verify kernels are fused.

---

## 6. v4 (`NWL-1`, 102,276 Params): Cross-Layer Attention, Polar-Express NorMuon & Sparse MoE Generalization

To address v3's limitations (LoRA Muon divergence, v3 Stage B fixed curvature placeholders, shared inner/outer splits, and eager `.item()` sync overhead), we designed **`NWL-1`** (`102,276` parameters, `411 KB` in `checkpoints/nwl1.pt`):

- **Architecture:** Level-1 `GlobalGRU (32d)` + Level-2 Fermion-inspired `Cross-Layer Tensor Attention (80d, 4 heads)` + `TensorGRU (80d)` running in **one batched pass** over all model tensors + Level-3 FiLM-modulated `ParamMicroMLP (h=12)` modulating **`Polar-Express NorMuon`** (5-step minimax optimal polar decomposition + adaptive row-wise normalization + safe aspect clamping `1.0` for thin low-rank matrices, `≤ 2.0` otherwise).
- **6-Architecture Proxy Soup (`171K–600K`):** `DenseGQA (599K)`, `HybridO1MoD (600K)`, `SparseMoE (340K)`, `LoRA-LM (101K)`, `CompactCNN (207K)`, and `ConvAE-MSE (171K)`.
- **Zero-Shot Multi-Architecture Results (2 seeds, Tesla T4):**
  - **`YOCO-Medium 13.5M` (120 steps):** `NWL-1` reached **`1.954 ± 0.007` (`ppl 7.06`)**, beating both `NorMuon` (`2.068`, `ppl 7.91`) and `AdamW` (`2.433`, `ppl 11.39`).
  - **`SparseMoE-Large 14.4M` (8 experts Top-2, 100 steps):** `NWL-1` reached **`2.179 ± 0.015` (`ppl 8.84`)**, beating both `NorMuon` (`2.311`, `ppl 10.08`) and `AdamW` (`2.496`, `ppl 12.14`).
  - **`ResNetTiny 4.0M` (CIFAR-10, 120 steps):** `NWL-1` reached `1.432` (`47.42%` acc), doubling `AdamW` (`23.69%`), behind `NorMuon` (`51.95%`).
  - **`WideConvAE 1.0M` (CIFAR-10 RGB MSE, 120 steps):** `NWL-1` reached `0.0739` MSE vs `0.2110` (`AdamW`, 2.85× better) and `0.0533` (`NorMuon`).
- **Zero-Shot `Qwen/Qwen2.5-3B` 4-bit QLoRA (`29.93M` LoRA params, 50 steps):**
  - **`NorMuon (PolarExp, LoRA-safe)`** eliminated v3's Muon divergence completely and beat both `AdamW` baselines: **`ppl 13.80 → 6.90`** (`loss 1.932`, `1656 ms/st`) vs `AdamW (2e-4)` `7.04` (`844 ms/st`) and `AdamW (1e-3)` `7.06` (`867 ms/st`).
  - **`NWL-1 (102K, 0.2×)`** matched `AdamW` at **`ppl 13.80 → 7.06`** (`loss 1.955`, `2513 ms/st`), while `NWL-1 (raw 1.0×)` diverged (`ppl 1592.8`) due to pretraining-scale `lr_2d ≈ 0.018`.
- **Curved Sparse Doubling Leap-of-Faith (`NWL-1.0` final, `102,357` params, `results/nwl1/leap_boost_results.json`):** Upgrading to a **Straight-Through Estimator (STE) sparse gate** (exact `0.0` below `0.15` in forward, smooth sigmoid gradient in backward — preventing dead-ReLU collapse), zig-zag-cancelling slow velocity (`v_slow`, `β=0.94`) + learned acceleration mix, and **Doubling + Binary-Search Line Search** (`1.0 → 2.0 → 4.0 → 8.0` or backtrack `0.5 → 0.25 → 0.125 → rollback`) achieved **genuine backprop and wall-clock acceleration**:
  - **`YOCO-Medium 13.5M` (`leap_k=4`):** `71.4%` accept (`α=1.00`, `ΔL=-0.0185`), beat `no_leap` (`loss 2.095 / ppl 8.12` vs `2.123 / ppl 8.35`), reaching `no_leap`'s final loss with **`33.3%` fewer backprops (`80.0/120`)** and **`19.0%` faster real wall-clock time (`24.89s` vs `30.71s`)**!
  - **`ResNetTiny 4.0M CIFAR-10`:** `leap_k=4` beat `no_leap` by **`-0.103` loss and `+2.18%` acc (`47.00%` vs `44.82%`)** (`85.7%` accept, `α=1.36`); `leap_k=6` achieved **`94.7%` accept (`α=1.48`)** and **`39.4%` fewer backprops (`72.7/120`)**.
  - **`SparseMoE-Large 14.4M`:** **`100.0%` accept** (`leap_k=6`) and **`91.3%` accept** (`leap_k=4`, `α=1.02`), while zero-recompile `torch.compile` cut step times to **`255.9 ms/st`** (`YOCO-Medium`, -23.9%) and **`519.9 ms/st`** (`SparseMoE-Large`).
- **Long-Horizon 1,000-Step Proof (`results/nwl1/long_horizon_1000_results.json`):** Adding continuous horizon features (`log_step`, `train_progress`) and a multi-horizon Stage-A/B curriculum (early `0..15`, mid `40..90`, late `120..200` warmups evaluated on held-out `probe` loss) completely eliminated late-horizon overfitting (`3.213 → 1.689` at step 1,000 on `YOCO-Medium 13.5M`). **`NWL-1 1.0 (Self-Scheduled, NO external LR schedule)`** converged monotonically (`end = best = 1.6887`, `ppl 5.41`, `228.7 ms/st`), matching `AdamW + Warmup + CosineLR` (`1.6800`, `ppl 5.37`) without any external schedule, while `NorMuon (PolarExp) + Warmup + CosineLR` reached `1.5657` (`ppl 4.79`).
- **Zero-Clone Triton Pass-1/Pass-2 + FP16 Batched BMM (`src/triton_fused.py`, `results/nwl1/opt_round2_results.json`):** Fusing Pass-1 moments/stats and Pass-2 Micro-MLP/weight/velocity/cosine updates into two zero-clone `@triton.jit` kernels plus FP16 batched `torch.bmm` Polar-Express NorMuon **beat `NorMuon` in wall-clock speed** on both **`Qwen2.5-3B` 4-bit QLoRA (`961.1 ms` vs `1574.3 ms`, `4.87×` faster optimizer, `-70.7%` vs Pre-ZeroSync!)** and **`SparseMoE-Large 14.4M` (`186.3 ms` vs `254.4 ms`, `2.43×` faster optimizer; `166.8 ms` at 3-step PE)**, and tied `NorMuon` on **`YOCO-Medium 13.5M` (`140.9 ms` at 3-step PE / `159.1 ms` at 5-step)**!

---

## 7. v2.0 (`NWL-2`, 1,004,656 Params) + `R6` Triton CUDA-Graph Kernel

To scale beyond `NWL-1`'s `102K` capacity, fix `raw 1.0×` QLoRA divergence, enable true `total_steps=None` horizon-free convergence, and push GPU efficiency past PyTorch `AdamW`'s roofline, we developed **`NWL-2`** (`1,004,656` parameters, `4.0 MB` in `checkpoints/nwl2-1m.safetensors`) paired with **`R6`** (`src/triton_r6.py`):

- **Architecture (`src/nwl2.py`):**
  - Level-1 `GlobalGRU (64d)` tracking 16 scale-invariant signals including stagnation features (`steps_since_best`, `plateau_ratio`, `has_total_steps`) for genuine `total_steps=None` support.
  - Level-2 `2× Cross-Layer Transformer Blocks (d=192, 6 heads, SwiGLU)` + `TensorGRU (192d)` over 18 per-tensor features (`scale_invariant_meta=True` zeroing raw `log_fan_in/out` to prevent OOD width shrinkage, plus `spectral_cond` extracted for free from step-0 Polar Express Gram matrices).
  - Level-3 FiLM `ParamMicroMLP (h=12)` with **`scale_corr=True`** (`0.15 * base_rms * (corr - out_b)` on 2D matrices, eliminating rank-1 DC bias poison found in early unrolled meta-training) and dedicated `log_lr_low_rank`.
  - **Persistent On-Policy Pool Meta-Trainer:** Stage A decorrelated-horizon spectral imitation (`t_h ∈ [80..3000]` + `25%` `noH`) followed by Stage B unrolled meta-training (`K=8`, `50%` `total_steps=None`) on live on-policy model slots with paired held-out validation probes.
  - Drop-in `NWL2(torch.optim.Optimizer)` API (`src/nwl2.py`, re-exported in `src/optim.py`) with `set_loss()` for `GradScaler` compatibility and portable GPU (`flat`) ↔ CPU (`per_tensor`) `state_dict()` / `load_state_dict()`.
- **Multi-Architecture Suite (`results/nwl2/multi_arch_results.json`, `raw 1.0×`, 2–3 seeds, Tesla T4):**
  - *Note:* `build_sparse_moe_large` has `8,273,152` parameters (`8.27M`; earlier `v1.0` logs mislabeled it as `14.4M`).
  - `NWL-2` beats `AdamW + CosineLR` on **6/6** tasks and beats `NorMuon + CosineLR (0.018)` on **`ViT-Tiny CIFAR-10`** (`1.5346 ± 0.031` vs `1.5426`) and **`YOCO-Medium 13.5M` 1,000 steps** (`1.5909 ± 0.006` vs `1.6102`; `1.6194` with `total_steps=None`, and `1.6014` with zero-anchor variant).
  - `NorMuon + CosineLR` remains stronger on `ResNetTiny CIFAR-10` (`1.2336` vs `1.3103`), `YOCO_Alice_150` (`1.7036` vs `1.7814`), and `SparseMoE` (`120–500` steps).
- **`Qwen2.5-3B` 4-bit QLoRA (`results/nwl2/qwen3b_qlora_results.json`, `raw 1.0×`, unseen *Alice*, 80 steps):**
  - Eliminated `NWL-1`'s `1.0×` divergence completely (`lora_A` step-1 zero-grad FP16 overflow fixed): **`NWL-2 (raw 1.0×, total_steps=None)`** reached **`best 2.2189 (ppl 9.20)`** (matching `AdamW + Cos 2e-4` `2.2176 / ppl 9.18`), and **`NWL-2 (raw 1.0×, H=80)`** converged monotonically with zero overfitting (`end == best = 2.2397 / ppl 9.39`), beating fixed `AdamW` (`end 2.3292`) and `NorMuon` (`best 2.2794`, `end 2.4108`).
- **Long-Horizon Real Pretraining — `Llama-32M` on `FineWeb-Edu` (`3,000` steps, `12.3M` tokens, `results/nwl2/fineweb_3000_*.json`):**
  - **`NWL-2 (raw 1.0×, H=3000)`** reached **`4.6478 (ppl 104.35)`** and **`NWL-2 (total_steps=None)`** reached **`4.7396 (ppl 114.39)`** (zero-anchor variant `4.6954 / ppl 109.44`), beating `AdamW + Cos` (`5.2632 / ppl 193.09`) and classic sum-buffer `NorMuon + Cos` (`4.8225 / ppl 124.27`).
  - **Key Control Ablation (`fineweb_3000_ema_ablation.json`):** Giving `NorMuon` itself **`EMA-Nesterov + b2=0.99 + wd=0.05`** (matching `NWL-2`'s fresher momentum update) dropped the `NorMuon` baseline from `4.8225 → 4.5599 (ppl 95.57)` (`4.6138` at `wd=1e-4`). `NWL-2` still led through step `2,000` with no warmup/scheduler, then trailed by `+0.088` in the final 1,000 steps — largely explained by `nwl2-1m`'s `g_wd <= 0.004` cap (`max_wd` is now configurable in `NWL2Config`).
- **`R6` Triton + CUDA Graph Kernel (`src/triton_r6.py`, `results/nwl2/r6_runtime_results.json`, `v2_final_gpu_verify.json`):**
  - Full-step CUDA Graph capture (`graph_captures=1`), constant-bank Micro-MLP Pass-2, Triton split-K skinny Polar Express for LoRA, folded NorMuon row-scaling, and `0.0 MB` transient VRAM (`-59` to `-174 MB` peak VRAM).
  - **Exceeds PyTorch `AdamW`'s zero-margin T4 physical roofline efficiency on all 3 benchmarked models:** `YOCO-13.5M` **`12.03 ms`** (`35.2%` floor vs `AdamW` `23.6%`), `SparseMoE-8.27M` **`10.53 ms`** (`21.2%` vs `18.5%`), `Qwen2.5-3B` LoRA (504t) **`23.39 ms`** (`106.9×` vs initial eager, `24.0%` vs `21.6%`).
  - On end-to-end **`Llama-32M` (`FineWeb-Edu`)**, `NWL-2 + R6` runs at **`304.4 ms/step`** (`opt 15.69 ms`, **`+1.4%`** over `AdamW` `300.1 ms`; **`+0.8%`** in 3-step PE).

---

## 8. Reproducibility

- Automated tests: `python -m unittest discover -s tests -v` (**34 unit tests**: 29 CPU + 5 CUDA/Triton tests in `tests/test_r6_cuda.py`, verified on Tesla T4 and in GitHub Actions CI).
- Zero-shot quickstarts: `python examples/quickstart_nwl2.py`, `python examples/quickstart_nwl1.py`, and `python examples/quickstart_zeroshot.py`.
- Pre-trained frozen checkpoints: `checkpoints/nwl2-1m.safetensors` (`4.0 MB`, `1,004,656` params) and `checkpoints/nwl1-110k.safetensors` (`411 KB`, `102,357` params).
- Unified raw data & figures: `results/nwl2/`, `results/nwl1/`, and `results/archive/`.
- Full runs: `python scripts/run_long_fineweb_v2.py`, `python scripts/run_nwl2_qlora.py`, `python run_nwl2_ablations.py`, and `python run_nwl1.py`.
