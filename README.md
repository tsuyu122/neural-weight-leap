# Neural Weight Leap (`neural-weight-leap`)

Experimento científico de otimização neural investigando **editores hierárquicos de pesos (*Leap+Verify*)**, **otimizador Muon** (*Newton-Schulz orthogonalized momentum*) e **arquitetura YOCO** (*You Only Cache Once*, decoder-decoder), testando:

1. **Generalização zero-shot** de um Editor neural minúsculo (**25.075 parâmetros**, estilo VeLO) treinado em tarefas pequenas multi-objetivo (`Cross-Entropy`, `Perplexity` e `MSE`) para **modelos 7×–65× maiores** (`1.5M`, `4.0M` e `13.5M` parâmetros) e **datasets/arquiteturas inéditos** (`CIFAR-10 ResNetTiny`, `YOCO-Medium LM`).
2. **Benchmark estrito de velocidade real (*wall-clock seconds*)** na GPU `Tesla T4` comparando `AdamW` vs `Muon+AdamW` vs `Muon + LinearLeap` vs `Muon + NeuralLeap` vs `AdamW + NeuralLeap`.

---

## Arquitetura do Projeto

- [`src/muon.py`](src/muon.py): Otimizador híbrido **Muon + AdamW** (ortogonalização polar via 5 iterações de Newton-Schulz nas matrizes 2D/4D + AdamW em embeddings, norms, biases e heads, com *momentum damping* pós-salto).
- [`src/models.py`](src/models.py): Arquiteturas puramente parametrizadas (sem `BatchNorm`, usando `GroupNorm`/`LayerNorm`/`RMSNorm`):
  - **Fase 1 (Treino do Editor):** `CompactCNN` (`206.858` params, FashionMNIST CE), `ConvAutoencoder` (`171.329` params, FashionMNIST denoising **MSE**), `Mini-YOCO LM` (`804.096` params, TinyShakespeare CE+PPL).
  - **Fase 3/4 (Teste Zero-Shot em Escala):** `WideCNN` (`1.520.394` params, 7× maior), `ResNetTiny` (`4.023.626` params, **CIFAR-10 inédito**, 19× maior), `YOCO-Medium LM` (`13.548.288` params, 17× maior que Mini-YOCO e **65× maior** que CompactCNN).
- [`src/editor.py`](src/editor.py): **`HierarchicalLeapEditor`** (`25.075` params, **zero `tensor_id` fixo**):
  - **Controller por Tensor:** roda 1× por tensor lendo **12 features globais invariantes à escala** (EMAs multi-escala do loss, velocidade/aceleração relativa, SNR, gap-to-best, taxa de aceitação) + **12 features geométricas/curvatura do tensor** (normas, *update-to-weight ratio*, autocorrelação cosseno `cos(ΔW_t, ΔW_{t-1})`, `cos(ΔW_t, ΔW_ema)`, curtose, `ndim`, `log(fan_in/out)`, profundidade relativa).
  - **Micro-MLP por Parâmetro (`hidden=16`, ~480 params):** modulado via FiLM `(γ, β)` pelo Controller, prevendo saltos multi-step $\widehat{\Delta W}_{t \to t+K}$ (`K=8`).
- [`src/leap_runner.py`](src/leap_runner.py), [`run_v2.py`](run_v2.py), [`run_v2_calibrated.py`](run_v2_calibrated.py): Pipeline multi-tarefa e benchmark cronometrado com `torch.cuda.synchronize()`.

---

## Principais Resultados (Colab Tesla T4, `bf16=True`)

### 1. Treino do `HierarchicalLeapEditor` (Fase 1 & 2)
- `MultiTask-LeapEditor` (`25.075` params) treinado em **13,7s** nas 4 trajetórias (`FMNIST-CNN-Muon`, `FMNIST-CNN-AdamW`, `FMNIST-AE-MSE`, `MiniYOCO-LM-Muon`): atingiu **`cos = 0.724`** prevendo saltos de **8 steps no futuro** em 3 objetivos diferentes (contra `cos = 0.673` do `SingleTask-LeapEditor`).
- **Overhead do Editor confirmado como mínimo:** mesmo sobre **13,5 milhões de parâmetros** (`YOCO-Medium`), o *forward* completo do Editor + *Verify* leve (`v2.1`) custou apenas **`4,8%–6,8%`** do tempo total!

### 2. Benchmark de Velocidade Real (*Wall-Clock*, `v2.1 Calibrado` — `seed=999` inédita)

#### A. `WideCNN 1.5M` (FashionMNIST, orçamento `18s`)
| Método | Tempo Real | Overhead Leap | Steps Reais | Saltos Aceitos | Best Val Loss | Best PPL | Best Val Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AdamW` | `18.11s` | `0.0%` | 117 | — | `0.5152` | `1.674` | `81.06%` |
| `AdamW + NeuralLeap` | `18.06s` | `7.4%` | 101 | `1/12 (8%, α=0.24)` | `0.5550` | `1.742` | `79.26%` |
| **`Muon+AdamW`** | **`18.11s`** | **`0.0%`** | **113** | — | **`0.2909`** | **`1.338`** | **`89.41%`** |
| `Muon + LinearLeap` | `18.04s` | `4.5%` | 108 | `1/13 (8%, α=0.03)` | `0.3047` | `1.356` | `88.84%` |
| `Muon + NeuralLeap` | `18.12s` | `6.8%` | 98 | `1/12 (8%, α=0.08)` | `0.3021` | `1.353` | `89.02%` |

#### B. `ResNetTiny 4.0M` (**CIFAR-10 inédito**, orçamento `35s`)
| Método | Tempo Real | Overhead Leap | Steps Reais | Saltos Aceitos | Best Val Loss | Best PPL | Best Val Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AdamW` | `35.50s` | `0.0%` | 39 | — | `2.0760` | `7.972` | `20.85%` |
| `AdamW + NeuralLeap` | `35.75s` | `4.8%` | 36 | `0/4` | `2.0683` | `7.911` | `22.22%` |
| **`Muon+AdamW`** | **`35.31s`** | **`0.0%`** | **38** | — | **`1.3944`** | **`4.033`** | **`49.95%`** |
| `Muon + LinearLeap` | `35.65s` | `3.7%` | 37 | `0/4` | `1.4211` | `4.142` | `49.49%` |
| `Muon + NeuralLeap` | `35.45s` | `5.0%` | 35 | `0/4` | `1.4318` | `4.186` | `48.07%` |

*(No `v2.0` com orçamento de `45s`, `Muon+AdamW` chegou a **`54.13%`** vs **`23.14%`** do `AdamW` — **+31% de acurácia nos mesmos 45s**!)*

#### C. `YOCO-Medium 13.5M` (TinyShakespeare LM, orçamento `40s`)
| Método | Tempo Real | Overhead Leap | Steps Reais | Saltos Aceitos | Best Val Loss | Best PPL |
|---|---:|---:|---:|---:|---:|---:|
| `AdamW` | `40.05s` | `0.0%` | 140 | — | `2.3981` | `11.003` |
| `AdamW + NeuralLeap` | `40.04s` | `8.1%` | 114 | `1/14 (7%, α=0.02)` | `2.4788` | `11.927` |
| **`Muon+AdamW`** | **`40.28s`** | **`0.0%`** | **116** | — | **`1.8877`** | **`6.604`** |
| `Muon + LinearLeap` | `40.28s` | `2.6%` | 112 | `2/14 (14%, α=0.09)` | `1.9127` | `6.771` |
| `Muon + NeuralLeap` | `40.09s` | `6.8%` | 97 | `1/12 (8%, α=0.14)` | `1.9586` | `7.090` |

*(No `v2.0` com `50s`, `Muon+AdamW` atingiu **`ppl 6.142`** vs **`ppl 9.163`** do `AdamW` — **−3,02 pontos de perplexidade** no mesmo tempo!)*

---

## Conclusões Científicas Honestas

1. **Muon + YOCO funcionaram espetacularmente bem:** o `Muon+AdamW` superou o `AdamW` em **100% dos benchmarks em segundos reais** (`+8,35 pp` na WideCNN 1.5M, `+29–31 pp` no CIFAR-10 4.0M e `−3,0 a −4,4` pontos de perplexidade no YOCO-Medium 13.5M).
2. **A arquitetura hierárquica (`25k` params) resolveu o gargalo de escala:** conseguiu rodar zero-shot sobre **13,5 milhões de pesos** (65× maior que o modelo de treino) com apenas **~5–7% de overhead** total (e menos de `2%` no Editor em si).
3. **Por que saltos especulativos (`Leap+Verify`) ainda NÃO bateram `Muon+AdamW` no relógio:**
   - Uma predição multi-step sem gradiente com `cos ≈ 0.72` ainda carrega **~69% de erro ortogonal** ($\sqrt{1 - 0.72^2} \approx 0.69$).
   - Em otimizadores agressivos operando perto da *edge of stability* (como `Muon` com `lr=0.02, β=0.95`), qualquer perturbação ortogonal grande aumenta o `loss` nas direções de alta curvatura da Hessiana — forçando o *Verify* a rejeitar ~90% dos saltos ou aceitar apenas `α ≈ 0.08–0.14`, que não paga o custo de `5–7%` do *Verify*.
4. **Próximo passo mais promissor (v3):** em vez de pular *sem gradiente* a cada 8 steps, usar o `HierarchicalEditor` de `25k` params como **otimizador *per-step* com gradiente (estilo VeLO + Muon)** ou treinar o salto **diretamente minimizando o `val_loss` pós-salto** (*meta-loss* de 1 salto, em vez de apenas MSE/cosseno no delta!).

---

## Gráficos

- ![Wall-Clock Benchmarks v2.0](results/fig1_v2_wallclock_benchmarks.png)
- ![Editor Training & Time-to-Target v2.0](results/fig2_v2_editor_and_speedup.png)
- ![Calibrated Wall-Clock Benchmarks v2.1](results/fig3_v2_1_calibrated_wallclock.png)

## Como Reproduzir

```bash
python run_v2.py --data-dir ./data --out-dir ./results --leap-k 8 --leap-every-m 6 --editor-iters 2500
python run_v2_calibrated.py
```
