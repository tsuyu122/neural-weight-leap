# Legacy: earlier experiments

Earlier experiments of Neural Weight Leap, kept for reproducibility. Nothing in the `nwl` package
imports from this folder, and it is not part of the installed distribution. The history of these
experiments is in [`docs/history.md`](../docs/history.md).

| Path | Contents |
|---|---|
| `first_prototype/` | The 102K-parameter prototype (NWL-1) that came before the current model |
| `editor.py`, `leap_runner.py` | v1/v2 trajectory and imitation "leap" editors |
| `neural_opt.py`, `muon.py` | v3 learned optimizer (~25K parameters) and its Muon baseline |
| `run_v2.py`, `run_v2_calibrated.py`, `run_v3.py` | Experiment runners |
| `run_ablation_v15.py` | NWL-1 / NWL-1.5 ablation |
| `run_llm_qlora_zeroshot.py` | v3 checkpoints on Qwen2.5-3B QLoRA |
| `checkpoints/` | v2/v3 weights |
| `results/` | Raw results and figures of v1, v2 and v3 |
| `examples/`, `tests/`, `notebooks/` | v3 quickstart, sanity tests and notebook |

Run everything from the repository root, after `pip install -e .`:

```bash
python -m legacy.examples.quickstart_zeroshot
python -m unittest discover -s legacy/tests -t .
python -m legacy.run_v3 --data-dir ./data
python -m legacy.first_prototype.quickstart
```

The v2 runners were written for Google Colab and default to `/content/...` paths
(`run_v2_calibrated.py` hardcodes them). The paths recorded inside
`results/unified_summary.json` are the ones used when it was generated.
