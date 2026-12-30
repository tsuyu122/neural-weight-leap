# NWL-2.5 experiment

**Status: under evaluation. No NWL-2.5 checkpoint is released and no gain is claimed.**

## Why

In the FineWeb-Edu 3,000-step control run, `NorMuon` with `g + 0.95 * EMA(g)` momentum and `wd=0.05`
reached 4.5599, against 4.6478 for NWL-2
([`fineweb_3000_ema_ablation.json`](../results/nwl2/fineweb_3000_ema_ablation.json), one seed each).
The [original control script](original/fineweb_ema_control.py) shows that momentum and row-variance
EMA (0.95) match NWL-2; `b2=0.99` was Adam's second beta. The main remaining difference is weight
decay: NWL-2 learns it with a ceiling of 0.004.

The candidate is `NWL27_wd05_a20`, trained on 2026-12-27 with `max_wd=0.08`. An earlier attempt to
also raise `base_beta2` to 0.99 (`train_nwl25.py`) rested on a misreading of the label and is not
being evaluated.

The reference protocol is 4,096 tokens per step (batch 8, length 256, 2 accumulation) on 25M tokens of
FineWeb-Edu. `eval_nwl25.py` uses it.

## Release criterion

Fixed before any run. All must hold, otherwise there is no release:

1. FineWeb-Edu, 3,000 steps, mean of 3 seeds: NWL-2.5 final loss below 4.5599 by more than 2 of its
   standard deviations.
2. The same margin below the control re-run on the same seeds.
3. No task in the multi-architecture suite, and no QLoRA method, more than 1% worse than NWL-2.
4. Optimizer step time no more than 10% above NWL-2.

`eval_nwl25.py` computes this and writes `results/nwl25/verdict.json`. Missing data gives
`incomplete`, never `pass`. If it fails, record the numbers in `docs/` as a negative result.

## Running

Needs an NVIDIA GPU.

```bash
pip install -e . datasets tiktoken
pip install -r requirements-qlora.txt triton
python scripts/eval_nwl25.py --nwl25 path/to/candidate.safetensors
```

CPU check of the code paths (seconds, synthetic data, not a result):

```bash
python scripts/eval_nwl25.py --smoke
```
