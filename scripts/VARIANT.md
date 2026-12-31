# Weight-decay variant experiment

**Status: evaluated on 2026-12-30 and not released. See [the negative result](../docs/weight-decay-experiment.md).**

## Why

In the FineWeb-Edu 3,000-step control run, `NorMuon` with `g + 0.95 * EMA(g)` momentum and `wd=0.05`
reached 4.5599, against 4.6478 for NWL
([`fineweb_3000_ema_ablation.json`](../results/nwl/fineweb_3000_ema_ablation.json), one seed each).
The [original control script](original/fineweb_ema_control.py) shows that momentum and row-variance
EMA (0.95) match NWL; `b2=0.99` was Adam's second beta. The main remaining difference is weight
decay: NWL learns it with a ceiling of 0.004.

The candidate was a model, trained on 2026-12-27 with `max_wd=0.08`.

The reference protocol is 4,096 tokens per step (batch 8, length 256, 2 accumulation) on 25M tokens of
FineWeb-Edu. `eval_variant.py` uses it.

## Release criterion

Fixed before any run. All must hold, otherwise there is no release:

1. FineWeb-Edu, 3,000 steps, mean of 3 seeds: the variant's final loss below 4.5599 by more than 2 of its
   standard deviations.
2. The same margin below the control re-run on the same seeds.
3. No task in the multi-architecture suite, and no QLoRA method, more than 1% worse than NWL.
4. Optimizer step time no more than 10% above NWL.

`eval_variant.py` computes this and writes `results/variant_wd/verdict.json`. Missing data gives
`incomplete`, never `pass`. If it fails, record the numbers in `docs/` as a negative result.

## Running

Needs an NVIDIA GPU.

```bash
pip install -e . datasets tiktoken
pip install -r requirements-qlora.txt triton
python scripts/eval_variant.py --variant path/to/candidate.safetensors
```

CPU check of the code paths (seconds, synthetic data, not a result):

```bash
python scripts/eval_variant.py --smoke
```
