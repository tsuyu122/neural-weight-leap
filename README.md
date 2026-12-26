# Neural Weight Leap

A small neural network (about 25,000 parameters) that writes the weight updates of a much larger
network, in place of an optimizer such as AdamW.

It is trained only on three small models (171K to 804K parameters) and then used, frozen, on larger
models it has never seen (1.0M to 13.5M parameters). This repository holds the code, the trained
checkpoints, the results and the [technical report](PAPER_REPORT.md) of that experiment.

## Results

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

## Experimental Progression (v1 → v2 → v3)

All results from the three iterations of this project are unified under [`results/`](results/):

| Stage | Folder | What was tested | Key result |
|---|---|---|---|
| **v1** | [`results/v1_trajectory_editor/`](results/v1_trajectory_editor/) | Single-step weight editor (`213K` params) on `CompactCNN` (`207K`), cold/mid/half-trajectory tests, `loss/ppl` ablation, 90% gradient-free coasting | Adding `loss/ppl` cut open-loop drift by **3.5×**; 90% gradient-free coasting beat `Real-Only` and `ConstMom` on unseen seed `999` (`+1.29%` acc) |
| **v2** | [`results/v2_imitation_leap/`](results/v2_imitation_leap/) | Hierarchical `25K`-param editor (`0` hardcoded tensor IDs) trained by delta imitation only (`K=8` leaps), scaled to `1.5M–13.5M` with Muon & YOCO | Confirmed `<2%` editor overhead at `13.5M`, but imitation-only leaps overshot steep valleys (`0–8%` acceptance) |
| **v3** | [`results/v3_scientific_proof/`](results/v3_scientific_proof/) | Direct `val_loss` meta-training (`functional_call`) for `NeuralOpt-Pure`, `NeuralOpt-Muon`, and `Meta-Leap`, 3 seeds + `207K → 44.9M → 7B` scaling curve | `Meta-Leap` acceptance jumped to **50–100%**; `NeuralOpt-Pure` beat `AdamW` in wall-clock time on `ResNetTiny 4.0M` and `YOCO-Medium 13.5M` |

## How it works

```mermaid
flowchart LR
    G["Loss history<br/>(12 features)"] --> C["Tensor controller<br/>runs once per tensor"]
    T["Tensor shape and recent updates<br/>(12 features)"] --> C
    C -->|"FiLM"| M["Small MLP<br/>runs on every parameter"]
    P["Gradients, recent updates, weights"] --> M
    M --> U["Weight update"]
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

## Limitations

- NeuralOpt-Muon does not beat Muon+AdamW in training time. It runs a Python loop over the tensors,
  which is slow.
- The runs last 16 to 26 seconds. Longer training, with warmup and a learning-rate schedule, was not
  tested.
- The largest model trained is 13.5M parameters. Speed was measured up to 44.9M, and the figures for
  larger sizes in the report are extrapolations.
- Everything was measured on a single Tesla T4.

## Running it

Python 3 with PyTorch 2, torchvision, NumPy and Matplotlib:

```bash
pip install -r requirements.txt
```

Run the tests and the zero-shot quickstart example (both work on a CPU):

```bash
python -m unittest tests/test_v3_sanity.py -v
python examples/quickstart_zeroshot.py
```

Run the full experiment, preferably on a GPU. FashionMNIST, CIFAR-10 and TinyShakespeare are
downloaded automatically:

```bash
python run_v3.py --data-dir ./data --out-dir ./out --ckpt-dir ./out/checkpoints --seeds 101,202,303
```

This trains the small networks again and writes to `out/`, so the published results and checkpoints
stay as they are.

## Files

| Path | Content |
|---|---|
| `src/neural_opt.py` | NeuralOpt, the learned optimizer (`25K` params) |
| `src/editor.py` | Meta-Leap, the network that predicts multi-step jumps |
| `src/datasets.py` | Shared dataset loaders (FashionMNIST, CIFAR-10, TinyShakespeare) |
| `src/leap_runner.py` | Trajectory recording and wall-clock benchmark engine |
| `src/muon.py`, `src/models.py` | Muon optimizer and target architectures (CNN, ResNet, Autoencoder, YOCO) |
| `run_v3.py` | Main reproducible experiment script |
| `examples/quickstart_zeroshot.py` | Minimal script loading a frozen checkpoint to train a new model |
| `checkpoints/` | The three trained editors, about 107 KB each |
| `results/` | Unified results across `v1_trajectory_editor/`, `v2_imitation_leap/`, `v3_scientific_proof/`, and `unified_summary.json` |
| `scripts/legacy/` | Preliminary v2 experiment scripts |
| `notebooks/` | Colab notebook (`neural_weight_leap_v3.ipynb`) |
| `tests/` | Six unit tests (also run in GitHub Actions CI) |
| `PAPER_REPORT.md` | Full technical report |
| `LICENSE` | MIT License |
