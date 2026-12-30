# NWL-2 and the R6 runtime

The current model. Earlier generations are in [`history.md`](history.md). All numbers were measured by
the author on a Tesla T4; those below come from the JSON files in [`results/nwl2/`](../results/nwl2/)
unless they are listed under [Reported without raw data](#reported-without-raw-data).

## Model

NWL-2 is a 1,004,656-parameter (4.0 MB) network that modulates two hand-written update directions
rather than producing updates from scratch: Polar-Express NorMuon for hidden matrices and Adam for
vectors, embeddings and heads.

- **GlobalGRU (64d)** over 16 scale-invariant loss features, including stagnation features
  (`steps_since_best`, `plateau_ratio`, `has_total_steps`) so that `total_steps=None` works.
- **2 cross-layer Transformer blocks (d=192, 6 heads, SwiGLU) and a TensorGRU (192d)** over 18
  features per tensor, run once per step over all tensors. The released checkpoint uses
  `scale_invariant_meta=True` (raw `log_fan_in/out` zeroed) and takes `spectral_cond` from the step-0
  Polar Express Gram matrix.
- **FiLM micro-MLP (8-12-12-1)** per parameter, producing a correction scaled by the base direction's
  RMS (`scale_corr=True`), plus learned per-tensor step and weight-decay scalars.
- Base momentum: `g_nes = g + 0.95 * EMA(g)`; row-variance EMA 0.95; learned weight decay at most 0.004.

## Meta-training

Stage A imitates the spectral optimizer with a cosine schedule, sampling the horizon and the virtual
progress independently (25% without horizon). Stage B unrolls 8 steps on a pool of live models that
only NWL-2 itself advances (50% with `total_steps=None`), scored on paired held-out batches. The
run that produced the released checkpoint is
[`scripts/original/train_nwl2_release.py`](../scripts/original/train_nwl2_release.py).

## Results

### Multi-architecture suite

Final loss, `lr_mult=1.0`, mean ± std. Source: `multi_arch_results.json`.

| Task | Steps | Seeds | NorMuon + cosine (0.022) | NWL-2 | NWL-2, `total_steps=None` |
|---|---:|---:|---:|---:|---:|
| YOCO 13.5M, Alice | 150 | 3 | **1.6482 ± 0.0195** | 1.7814 ± 0.0202 | |
| SparseMoE 8.27M, Alice | 120 | 3 | **2.0106 ± 0.0196** | 2.2382 ± 0.0033 | |
| ResNetTiny 4.0M, CIFAR-10 | 120 | 3 | **1.2423 ± 0.0055** | 1.3103 ± 0.0305 | |
| ViT-Tiny, CIFAR-10 | 120 | 3 | 1.5578 ± 0.0130 | **1.5346 ± 0.0309** | |
| YOCO 13.5M, TinyShakespeare | 1,000 | 2 | 1.7581 ± 0.0492 | **1.5909 ± 0.0058** | 1.6194 ± 0.0009 |
| SparseMoE 8.27M, TinyShakespeare | 500 | 2 | **1.7991 ± 0.0014** | 1.8937 ± 0.0062 | |

The ViT difference is smaller than the seed spread. A variant trained without the horizon anchor
(`NWL26_sc_022_noanc`) is worse on all tasks with a horizon and reaches 1.6014 on the 1,000-step task
with `total_steps=None`.

AdamW + cosine on the same six tasks, in table order: 2.2783, 2.3452, 2.0284, 1.7657, 1.7118, 2.0843
(one seed on the last), from `multi_arch_adamw.json`.

### Llama-32M on FineWeb-Edu, 3,000 steps

One seed (101), 4,096 tokens per step. Sources: `fineweb_3000_main.json`, `fineweb_3000_controls.json`,
`fineweb_3000_ema_ablation.json`.

| Optimizer | End validation loss | Perplexity |
|---|---:|---:|
| NorMuon, `g + 0.95 EMA(g)`, b2=0.99, wd=0.05, cosine | **4.5599** | 95.57 |
| NorMuon, same momentum, lr 0.022, wd=1e-4, cosine | 4.6138 | 100.86 |
| NWL-2, `total_steps=3000` | 4.6478 | 104.35 |
| NWL-2, `total_steps=None`, zero-anchor variant | 4.6954 | 109.44 |
| NWL-2, `total_steps=None` | 4.7396 | 114.39 |
| NorMuon sum-buffer, 0.018 / 2.5e-3, wd=0.05, cosine | 4.8225 | 124.27 |
| NorMuon sum-buffer, 0.018 / 9e-4, wd=0.05, cosine | 4.9381 | 139.51 |
| NorMuon sum-buffer, lr 0.022, cosine (main run) | 4.9779 | 145.17 |
| NorMuon sum-buffer, matched to NWL-2 (0.022, wd=1e-4), cosine | 5.1998 | 181.24 |
| AdamW, lr 6e-4, wd=0.05, cosine | 5.2632 | 193.09 |
| AdamW, lr 2.5e-3, wd=1e-4, cosine | 5.3081 | 201.96 |

Against the best control, NWL-2 with a horizon is ahead at step 1,500 (4.8991 vs 4.9694), level at
step 2,000 (4.7574 vs 4.7585) and behind from step 2,250 on.

![FineWeb-Edu curves](../results/nwl2/fig_nwl2_fineweb_3000.png)

The EMA-momentum controls (the first two rows) come from
[`scripts/original/fineweb_ema_control.py`](../scripts/original/fineweb_ema_control.py). Their momentum
and their row-variance EMA (0.95) are the same as NWL-2's; the `b2=0.99` in the run label is Adam's
second beta, used on vectors and embeddings. The main remaining difference is weight decay (0.05
against a learned value capped at 0.004). The follow-up is [`scripts/NWL25.md`](../scripts/NWL25.md).

### Qwen2.5-3B 4-bit QLoRA, 80 steps

Unseen text (*Alice*), one run each. Source: `qwen3b_qlora_results.json`.

| Optimizer | Best loss | End loss |
|---|---:|---:|
| AdamW 2e-4 + cosine | 2.2176 | 2.2293 |
| NWL-2, `total_steps=None` | 2.2189 | 2.2523 |
| AdamW 2e-4 | 2.2229 | 2.3292 |
| NWL-2, `total_steps=80` | 2.2397 | 2.2397 |
| NorMuon (LoRA settings) | 2.2794 | 2.4108 |

## R6 runtime

Triton kernels plus CUDA-Graph capture of the whole step, one global kernel each for pass 1 and pass 2,
in-place batched Polar Express, and FP16 optimizer states. Code: `nwl/triton_r6/`.

Optimizer step alone, median of 30, Tesla T4. Source: `r6_runtime_results.json`.

| Model | AdamW | R6, 5 PE steps | R6, 3 PE steps | Peak VRAM, AdamW / R6 |
|---|---:|---:|---:|---:|
| YOCO 13.5M | 5.05 ms | 12.03 ms | 10.18 ms | 286.6 / 321.0 MB |
| SparseMoE 8.27M | 3.89 ms | 10.53 ms | 8.87 ms | 177.9 / 203.5 MB |
| Qwen2.5-3B LoRA (504 tensors) | 12.13 ms | 23.39 ms | 19.37 ms | 574.8 / 662.0 MB |

Measured as floor time over step time, where the floor is the memory-bandwidth bound of each
optimizer's own traffic, R6 is at 35.2%, 21.2% and 24.0% and AdamW at 23.6%, 18.5% and 21.6%. This is
a kernel-efficiency figure: R6 is still about 2 to 3 times slower than AdamW per optimizer step,
because it does more work. R6 allocates no transient memory inside the step.

Full training step, Llama-32M, 20 steps (`v2_final_gpu_verify.json`):

| | Optimizer | Total | Peak VRAM |
|---|---:|---:|---:|
| AdamW | 11.35 ms | 300.1 ms | 2283.8 MB |
| NWL-2 R6, 5 PE steps | 15.69 ms | 304.4 ms (+1.4%) | 2436.6 MB |
| NWL-2 R6, 3 PE steps | 13.87 ms | 302.5 ms (+0.8%) | 2437.1 MB |

The 3,000-step FineWeb run above recorded a larger overhead (197.7 ms per step for NWL-2 against
170.0 ms for AdamW, +16%), with 4,096 tokens per step and the kernel before its optimization.

The default pass-2 kernel (`cwfast`) uses approximate `tanh`/`log2` and differs from the exact one by
about 3e-5 relative in the update. `R6_P2_IMPL = "cw"` is bit-exact with the scalar kernel.

## Reported without raw data

These appeared in the previous README and report, but no file in the repository contains them, so they
cannot be checked:

- Multi-architecture NorMuon + cosine at 0.018: 1.7036, 2.0752, 1.2336, 1.5426, 1.6102, 1.7838. At
  this rate the baseline is better than at 0.022 on ResNet, ViT, the 1,000-step and the 500-step task.
  NWL-2 is still ahead of it on ViT and the 1,000-step task.
- NorMuon at a fixed 0.015: 1.6171 (YOCO, Alice) and 1.9390 (SparseMoE, Alice).
- Per-step optimizer time of the first Python implementation (about 256, 445 and 2,500 ms) and the
  speed-ups quoted against it.

## Reproducing

```bash
python -m unittest discover -s tests -v        # 5 CUDA tests are skipped without a GPU
python examples/quickstart_nwl2.py
python run_nwl2_ablations.py                   # multi-architecture suite (CUDA)
python scripts/run_long_fineweb_v2.py --steps 3000
python scripts/run_nwl2_qlora.py --steps 80
```
