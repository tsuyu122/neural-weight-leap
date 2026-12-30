# NWL-2.5: negative result

**NWL-2.5 was not released.** The candidate (`NWL27_wd05_a20`, the NWL-2 design trained with
`max_wd=0.08`) failed the criterion in [`scripts/NWL25.md`](../scripts/NWL25.md), which was fixed
before the run. Measured on a Tesla T4 on 2026-12-30. Raw files and the computed verdict are in
[`results/nwl25/`](../results/nwl25/).

## FineWeb-Edu, Llama-32M, 3,000 steps, 3 seeds

Final validation loss, lower is better.

| Method | Mean | Std |
|---|---:|---:|
| NorMuon-EMA control, wd=0.05, cosine | **4.5645** | 0.0051 |
| NWL-2.5 candidate | 4.6281 | 0.0080 |
| NWL-2 (released) | 4.6494 | 0.0046 |

The candidate is 0.46% better than NWL-2 and 0.064 worse than the control. The criterion required it
to be below 4.5438. The control re-run on seed 101 differs from the original 4.5599 by 0.0066.

## Regressions against NWL-2 (limit +1%)

| Task | NWL-2 | NWL-2.5 | Change |
|---|---:|---:|---:|
| YOCO, Alice, 150 steps | 1.7813 | 1.8337 | +2.94% |
| YOCO, TinyShakespeare, 1,000 steps, no horizon | 1.6311 | 1.6638 | +2.01% |
| ViT, CIFAR-10, 120 steps | 1.5347 | 1.5577 | +1.50% |

The other multi-architecture tasks and both QLoRA methods stayed within the limit. Optimizer step time
failed on SparseMoE 8.27M (9.53 to 11.58 ms, +21.6%) and passed on the other two models. It is one
timing each and was not re-measured.

## What it means

A higher weight-decay ceiling alone does not close the gap to the NorMuon-EMA control on the long run,
and it costs loss on several short tasks. NWL-2 remains the released checkpoint.
