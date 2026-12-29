# NWL-2.5 experiment

**Status: prepared, not run. No NWL-2.5 checkpoint exists and no gain is claimed.** Only the code
paths have been exercised, on CPU with synthetic data.

## Why

In the FineWeb-Edu 3,000-step control run, `NorMuon` with `g + 0.95 * EMA(g)` momentum, a 0.99
second factor and `wd=0.05` reached 4.5599, against 4.6478 for NWL-2
([`fineweb_3000_ema_ablation.json`](../results/nwl2/fineweb_3000_ema_ablation.json), one seed each).

NWL-2 already uses `g + 0.95 * EMA(g)` as its base momentum. What still differs from that control:

| | NWL-2 | Control | NWL-2.5 candidate |
|---|---|---|---|
| NorMuon row-variance EMA (`base_beta2`) | 0.95 | 0.99 (assumed, see below) | 0.99 |
| Weight decay | learned, at most 0.004 (`max_wd`) | 0.05 | learned, at most 0.08 |

The control script was never committed. `NorMuonEMA` in [`nwl25_common.py`](nwl25_common.py) is a
reconstruction that reads the label's `b2=0.99` as the row-variance factor. The evaluation prints how
far its seed 101 lands from 4.5599; a large gap means the reconstruction is wrong and should be
settled before reading anything else.

The training script of the released NWL-2 checkpoint is not in the repository either. The recipe in
`train_nwl25.py` is a reconstruction, so `--variant nwl2-recipe` exists to separate the effect of the
recipe from the effect of the new base.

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

Needs an NVIDIA GPU. [`notebooks/nwl25_kaggle.ipynb`](../notebooks/nwl25_kaggle.ipynb) runs the whole
thing on a Kaggle T4; going by the timings recorded for NWL-2 runs, expect about 3 hours.

```bash
pip install -e . datasets tiktoken
pip install -r requirements-qlora.txt triton
python scripts/train_nwl25.py --variant nwl25
python scripts/eval_nwl25.py
```

CPU check of the code paths (seconds, synthetic data, not a result):

```bash
python scripts/train_nwl25.py --smoke
python scripts/eval_nwl25.py --smoke
```
