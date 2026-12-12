# DeBERTa Grid Search on Track 1 — Experiment Report

**Task:** SemEval-2027 Task 2, DiCo-NLI, Track 1 (English)
**Experiment:** 18-run hyperparameter grid search
**Method:** Method C (both directions per reciprocal pair with a consistency loss)
**Backbone:** `microsoft/mdeberta-v3-base`
**Source of record:** `notebooks/DiCoNLI_DeBERTa_Grid_Search_Colab.ipynb` (embedded execution outputs)
**Derived artifacts:** [`results/`](results/) and [`figures/`](figures/)

> **Scope of this document.** This is experiment documentation, not a research
> paper. It records what was actually executed and saved. No training run was
> repeated, and no metric was estimated or transcribed by hand. Every metric in
> this report was extracted programmatically from the completed notebook outputs,
> and every Markdown table was assembled from those extracted values; the
> extraction and verification procedure is documented in
> [`RESULTS_AND_FIGURES.md`](RESULTS_AND_FIGURES.md).

---

## 1. Summary of findings

| Role | Configuration | Best epoch | Dev loss | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Best dev HardCons** (rank 1) | λ=0.1, lr=3e-5, 5 epochs | 2 | 0.626057 | 0.775254 | 0.744326 | 0.784848 | 0.924188 | **0.841155** |
| **Best weighted F1** (rank 2) | λ=1.0, lr=3e-5, 5 epochs | 5 | **0.603821** | **0.818761** | **0.794970** | **0.819697** | 0.888087 | 0.837545 |

Both runs use seed 42, batch size 16 groups, and maximum sequence length 128.
The grid's ranking rule is dev HardCons first, then weighted F1, then dev loss.
The two configurations therefore represent different operating points rather
than a single dominant winner:

- Moving from the HardCons-selected run to the F1-selected run changes weighted
  F1 by **+0.043507**, macro F1 by **+0.050644**, accuracy by **+0.034849**,
  and dev loss by **−0.022236**, at a cost of **−0.003610** HardCons and
  **−0.036101** SoftCons.
- Learning rate and training length dominate the observed variation. λ has a
  small marginal effect over the three values tested.
- Per-class metrics and a confusion matrix exist only for the earlier
  single-run configuration equivalent to grid run #16. They are **not** the
  winner's metrics and are kept in a separate section below.

---

## 2. Objective and task

Track 1 is the English monolingual track of DiCo-NLI. Each instance consists of
two sentences (`text1`, `text2`) and one of four directional labels:

| Label | Meaning |
| :--- | :--- |
| `EQUIVALENCE` | The two sentences are equivalent |
| `FORWARD_ENTAILMENT` | `text1` entails `text2` |
| `BACKWARD_ENTAILMENT` | `text2` entails `text1` |
| `NEGATIVE_OTHER` | Neither entailment direction holds |

The task is evaluated both at the instance level (weighted F1, macro F1,
accuracy) and at the reciprocal-pair level (SoftCons, HardCons). Reciprocal
pairs are linked by `reverse_pair_id`: reversing a pair swaps
`FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT`, while `EQUIVALENCE` and
`NEGATIVE_OTHER` remain unchanged.

The experiment's objective was to measure how the consistency weight (λ), the
learning rate, and the number of epochs affect classification quality and
directional consistency for Method C, and to select a configuration under the
project's dev-HardCons-first criterion.

---

## 3. Data and preprocessing

### 3.1 Splits

| Split | Rows | Source file |
| :--- | ---: | :--- |
| Train | 3,042 | `final_data/train/dico_nli_train_track1_reference.csv` |
| Dev | 660 | `final_data/dev/dico_nli_dev_track1_reference.csv` |

### 3.2 Label distribution

| Label | Train | Dev |
| :--- | ---: | ---: |
| `FORWARD_ENTAILMENT` | 881 | 190 |
| `BACKWARD_ENTAILMENT` | 881 | 190 |
| `EQUIVALENCE` | 802 | 174 |
| `NEGATIVE_OTHER` | 478 | 106 |
| **Total** | **3,042** | **660** |

### 3.3 Reciprocal-pair coverage and grouped batching

| Quantity | Train | Dev |
| :--- | ---: | ---: |
| Rows with a non-empty `reverse_pair_id` | 2,564 | 554 |
| Reciprocal pairs | 1,282 | 277 |
| Rows without a reverse ID (unpaired) | 478 | 106 |

Method C keeps both directions of a reciprocal pair in the same training group,
which yields 1,760 training groups (1,282 pairs plus 478 unpaired rows), 110
training batches at 16 groups per batch, and 21 dev batches at 32 examples per
batch. Unpaired rows are retained once and do not contribute to the consistency
term.

### 3.4 Input construction

- `text1` and `text2` are tokenized jointly as a sentence pair.
- `max_length=128`, with truncation and dynamic padding per batch.
- The modelling columns are exactly `instance_id`, `text1`, `text2`, `label`,
  and `reverse_pair_id`. The reverse ID is used only for grouping; it is never
  an input feature.
- No `pair_id`, language tag, or gold label is exposed to the model.
- Dev labels are used only for per-epoch evaluation and checkpoint selection.

---

## 4. Model and training methodology

### 4.1 Architecture

A `microsoft/mdeberta-v3-base` cross-encoder with a four-way sequence
classification head. The reference notebook for the same backbone and head
reports **278,812,420** total parameters. The model is kept in fp32.

### 4.2 Method C objective

For every training group, both directions are scored. The total loss is

```text
L = CE(logits, labels) + λ · mean_over_pairs( Σ_k ( p_x[k] − p_rev[π(k)] )² )
```

where `p_x` and `p_rev` are the softmax distributions for the two directions of
a reciprocal pair, and `π` reverses the label order
(`FORWARD_ENTAILMENT ↔ BACKWARD_ENTAILMENT`; `EQUIVALENCE` and
`NEGATIVE_OTHER` map to themselves). The consistency term is computed only on
groups that contain a reciprocal pair.

### 4.3 Optimization

| Setting | Value |
| :--- | :--- |
| Optimizer | AdamW |
| Learning-rate schedule | Linear warmup, then linear decay |
| Warmup ratio | 0.1 |
| Weight decay | 1e-5 |
| Gradient clipping | 1.0 (global norm) |
| Gradient accumulation | 1 |
| Batch size | 16 groups |
| Evaluation batch size | 32 examples |
| Max sequence length | 128 |
| Precision | fp32 (no AMP) |
| Early-stopping patience | 5 epochs |
| Seed | 42 for every run |

No run triggered early stopping: every run completed its assigned 3 or 5 epochs
(72 epoch summaries in total).

### 4.4 Checkpoint selection and run ranking

These are two different procedures and should not be conflated:

1. **Within a run**, the model is evaluated on dev after every epoch, and the
   checkpoint is replaced only when dev HardCons is **strictly greater** than
   the best value seen so far. The first epoch attaining a given maximum is
   therefore retained; a later epoch that ties the printed HardCons is not
   substituted. All metrics reported for a run describe that retained
   checkpoint, and the final dev predictions are regenerated from it.
2. **Across runs**, the completed results table is sorted by dev HardCons
   (descending), then weighted F1 (descending), then dev loss (ascending). This
   is a comparison rule for finished runs, not a second checkpoint-selection
   pass.

Because exact ties in recorded HardCons occur (for example 0.837545 and
0.823105), the ranking can place two runs in an order that is not implied by
their weighted F1 alone. This behaviour is visible in Section 10.5.

---

## 5. Experimental environment

| Component | Recorded value |
| :--- | :--- |
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| CUDA capability | (7, 5) |
| PyTorch | 2.14.1+cu130 |
| Python runtime | 3.13 (from the notebook traceback) |
| `transformers` | 4.48.3 (declared pin) |
| `sentencepiece` | 0.2.0 (declared pin; first wheel build failed) |
| `seaborn` | ≥ 0.13 (declared) |
| Precision | fp32 |
| Recorded epoch duration | 31.5–42.6 s per epoch |
| Total recorded epoch time | 2,367.5 s (≈ 39.5 min) for 72 epochs |

The first dependency installation attempt failed while building the
`sentencepiece` wheel. The executed notebook then used
`pip install -q -U protobuf sentencepiece` before loading the tokenizer. This is
an environment note, not a change to the training procedure.

---

## 6. Grid-search configuration

The grid is the full Cartesian product of:

| Axis | Values |
| :--- | :--- |
| Consistency weight λ | 0.1, 0.5, 1.0 |
| Learning rate | 1e-5, 2e-5, 3e-5 |
| Epochs | 3, 5 |

That gives **3 × 3 × 2 = 18** runs. All other settings are fixed as listed in
Section 4.3. The exact 18 entries are recorded in
[`results/grid_configurations.csv`](results/grid_configurations.csv) and
[`results/sweep_track1_grid.yaml`](results/sweep_track1_grid.yaml).

Run names follow the pattern:

```text
track1_C_lam{λ}_lr{learning rate}_ep{epochs}_bs16_seed42
```

---

## 7. Metric definitions

All metrics are computed by the official scorer in `evaluation_functions/`.

- **Weighted F1** — per-label F1 weighted by dev support.
- **Macro F1** — unweighted mean of the four per-label F1 scores.
- **Accuracy** — fraction of dev instances whose predicted label matches gold.
- **SoftCons** — over the 277 reversible dev pairs, the fraction for which both
  predicted labels are reversible and the second prediction is the reverse of
  the first.
- **HardCons** — over the same 277 pairs, the fraction for which both predicted
  labels match their gold labels.
- **Dev loss** — mean cross-entropy over all 660 dev instances.

SoftCons rewards directional agreement even when both predictions are wrong;
HardCons requires both directions to be correct. This distinction explains why
SoftCons is consistently higher than HardCons.

---

## 8. Complete results for all 18 runs

Rows are ordered by the grid's ranking rule. `Best ep.` is the epoch of the
retained checkpoint. All metrics are from that checkpoint.

| Rank | λ | LR | Epochs | Best ep. | Dev loss | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1 | 3e-5 | 5 | 2 | 0.626057 | 0.775254 | 0.744326 | 0.784848 | 0.924188 | 0.841155 |
| 2 | 1.0 | 3e-5 | 5 | 5 | 0.603821 | 0.818761 | 0.794970 | 0.819697 | 0.888087 | 0.837545 |
| 3 | 0.5 | 3e-5 | 5 | 2 | 0.604102 | 0.767143 | 0.732388 | 0.778788 | 0.909747 | 0.837545 |
| 4 | 0.5 | 2e-5 | 5 | 3 | 0.648381 | 0.779660 | 0.753554 | 0.787879 | 0.906137 | 0.830325 |
| 5 | 0.5 | 3e-5 | 3 | 2 | 0.628267 | 0.772309 | 0.740409 | 0.781818 | 0.891697 | 0.826715 |
| 6 | 0.1 | 2e-5 | 5 | 5 | 0.604947 | 0.799360 | 0.773271 | 0.800000 | 0.873646 | 0.823105 |
| 7 | 1.0 | 3e-5 | 3 | 2 | 0.629020 | 0.769912 | 0.736427 | 0.780303 | 0.891697 | 0.823105 |
| 8 | 1.0 | 2e-5 | 5 | 3 | 0.644653 | 0.767838 | 0.736392 | 0.777273 | 0.884477 | 0.823105 |
| 9 | 1.0 | 2e-5 | 3 | 3 | 0.653086 | 0.745166 | 0.705080 | 0.759091 | 0.891697 | 0.819495 |
| 10 | 0.1 | 3e-5 | 3 | 2 | 0.618805 | 0.765884 | 0.734340 | 0.774242 | 0.888087 | 0.815884 |
| 11 | 0.1 | 1e-5 | 5 | 5 | 0.686916 | 0.729161 | 0.682571 | 0.750000 | 0.870036 | 0.815884 |
| 12 | 0.5 | 1e-5 | 5 | 5 | 0.704871 | 0.720818 | 0.675314 | 0.743939 | 0.888087 | 0.815884 |
| 13 | 1.0 | 1e-5 | 5 | 5 | 0.719466 | 0.707965 | 0.657785 | 0.736364 | 0.888087 | 0.815884 |
| 14 | 0.5 | 2e-5 | 3 | 3 | 0.660498 | 0.760557 | 0.727313 | 0.768182 | 0.891697 | 0.812274 |
| 15 | 0.1 | 2e-5 | 3 | 2 | 0.722089 | 0.719242 | 0.676254 | 0.743939 | 0.888087 | 0.801444 |
| 16 | 0.1 | 1e-5 | 3 | 3 | 0.945627 | 0.596540 | 0.531676 | 0.651515 | 0.866426 | 0.725632 |
| 17 | 0.5 | 1e-5 | 3 | 3 | 0.955241 | 0.594747 | 0.529960 | 0.648485 | 0.859206 | 0.722022 |
| 18 | 1.0 | 1e-5 | 3 | 3 | 0.989727 | 0.591127 | 0.526680 | 0.643939 | 0.866426 | 0.718412 |

Full run names and the machine-readable table are in
[`results/all_runs_results.csv`](results/all_runs_results.csv). The complete
72-row per-epoch log is in
[`results/per_epoch_training_log.csv`](results/per_epoch_training_log.csv).

### 8.1 Distribution of results

| Metric | Minimum | Maximum | Mean | Std. dev. |
| :--- | ---: | ---: | ---: | ---: |
| Dev loss | 0.603821 | 0.989727 | 0.702532 | 0.125928 |
| Weighted F1 | 0.591127 | 0.818761 | 0.732302 | 0.069380 |
| Macro F1 | 0.526680 | 0.794970 | 0.692151 | 0.082584 |
| Accuracy | 0.643939 | 0.819697 | 0.751683 | 0.052003 |
| SoftCons | 0.859206 | 0.924188 | 0.887084 | 0.016183 |
| HardCons | 0.718412 | 0.841155 | 0.805856 | 0.039809 |

Standard deviations are sample standard deviations across the 18 runs
(`ddof=1`). They describe variation between configurations, not seed variance:
every run used seed 42.

---

## 9. Best configurations

### 9.1 Best dev HardCons (rank 1)

**Configuration:** `track1_C_lam0.1_lr3e-05_ep5_bs16_seed42`
λ=0.1, lr=3e-5, 5 epochs, best epoch 2.

| Metric | Value |
| :--- | ---: |
| Dev loss | 0.626057 |
| Weighted F1 | 0.775254 |
| Macro F1 | 0.744326 |
| Accuracy | 0.784848 |
| SoftCons | 0.924188 |
| HardCons | 0.841155 |

Per-epoch trajectory:

| Epoch | Train loss | Dev loss | Weighted F1 | HardCons |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2798 | 0.9450 | 0.6096 | 0.7473 |
| 2 | 0.7353 | 0.6261 | 0.7753 | **0.8412** |
| 3 | 0.4205 | 0.7150 | 0.7695 | 0.8014 |
| 4 | 0.2775 | 0.6404 | 0.8013 | 0.7978 |
| 5 | 0.1827 | 0.6630 | 0.7999 | 0.8123 |

Training loss falls monotonically, but dev loss reaches its minimum at epoch 2
and then rises. HardCons also peaks at epoch 2. The retained checkpoint is
therefore the epoch-2 model, even though weighted F1 later reaches 0.8013 at
epoch 4. This is a clear example in the grid of the HardCons/F1 trade-off.

### 9.2 Best weighted F1 (rank 2)

**Configuration:** `track1_C_lam1_lr3e-05_ep5_bs16_seed42`
λ=1.0, lr=3e-5, 5 epochs, best epoch 5.

| Metric | Value |
| :--- | ---: |
| Dev loss | 0.603821 |
| Weighted F1 | 0.818761 |
| Macro F1 | 0.794970 |
| Accuracy | 0.819697 |
| SoftCons | 0.888087 |
| HardCons | 0.837545 |

This run also has the lowest dev loss, the highest macro F1, and the highest
accuracy in the grid.

Per-epoch trajectory:

| Epoch | Train loss | Dev loss | Weighted F1 | HardCons |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2987 | 0.9781 | 0.6044 | 0.7365 |
| 2 | 0.7845 | 0.6455 | 0.7579 | 0.8231 |
| 3 | 0.4796 | 0.6120 | 0.7958 | 0.8339 |
| 4 | 0.3417 | 0.5788 | 0.8037 | 0.8123 |
| 5 | 0.2304 | 0.6038 | **0.8188** | **0.8375** |

Unlike the HardCons-selected run, this trajectory improves on both axes late:
weighted F1 and HardCons both reach their maximum at epoch 5. Dev loss is lowest
at epoch 4, but the checkpoint rule selects on HardCons, so epoch 5 is retained.

### 9.3 Head-to-head comparison

| Metric | HardCons-best (rank 1) | F1-best (rank 2) | Difference (F1-best − HardCons-best) |
| :--- | ---: | ---: | ---: |
| Dev loss | 0.626057 | 0.603821 | −0.022236 |
| Weighted F1 | 0.775254 | 0.818761 | +0.043507 |
| Macro F1 | 0.744326 | 0.794970 | +0.050644 |
| Accuracy | 0.784848 | 0.819697 | +0.034849 |
| SoftCons | 0.924188 | 0.888087 | −0.036101 |
| HardCons | 0.841155 | 0.837545 | −0.003610 |

The F1-optimal configuration gives up 0.0036 HardCons for a 0.0435 gain in
weighted F1. If the downstream objective weights classification quality more
heavily than exact bidirectional correctness, rank 2 is the stronger operating
point. Under the stated HardCons-first selection rule, rank 1 remains the
selected configuration.
---

## 10. Comparisons between configurations

### 10.1 Top five and bottom three

Top five by the grid ranking:

| Rank | λ | LR | Epochs | Best ep. | Weighted F1 | HardCons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1 | 3e-5 | 5 | 2 | 0.775254 | 0.841155 |
| 2 | 1.0 | 3e-5 | 5 | 5 | 0.818761 | 0.837545 |
| 3 | 0.5 | 3e-5 | 5 | 2 | 0.767143 | 0.837545 |
| 4 | 0.5 | 2e-5 | 5 | 3 | 0.779660 | 0.830325 |
| 5 | 0.5 | 3e-5 | 3 | 2 | 0.772309 | 0.826715 |

Bottom three:

| Rank | λ | LR | Epochs | Best ep. | Weighted F1 | HardCons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.1 | 1e-5 | 3 | 3 | 0.596540 | 0.725632 |
| 17 | 0.5 | 1e-5 | 3 | 3 | 0.594747 | 0.722022 |
| 18 | 1.0 | 1e-5 | 3 | 3 | 0.591127 | 0.718412 |

All bottom-three runs combine the lowest learning rate with the shorter
schedule. Their dev loss is above 0.94, far from the 0.60–0.65 range of the
strong runs.

### 10.2 Main effects

Each row averages six runs for λ and learning rate, and nine runs for epochs.

| Parameter | Value | Runs | Mean HardCons | Std. HardCons | Mean weighted F1 | Std. weighted F1 | Mean macro F1 | Mean accuracy | Mean SoftCons | Mean dev loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| λ | 0.1 | 6 | 0.803851 | 0.040437 | 0.730907 | 0.072207 | 0.690406 | 0.750757 | 0.885078 | 0.700740 |
| λ | 0.5 | 6 | 0.807461 | 0.042878 | 0.732539 | 0.070581 | 0.693156 | 0.751515 | 0.891095 | 0.700227 |
| λ | 1.0 | 6 | 0.806258 | 0.043661 | 0.733462 | 0.078527 | 0.692889 | 0.752778 | 0.885078 | 0.706629 |
| LR | 1e-5 | 6 | 0.768953 | 0.051461 | 0.656726 | 0.068916 | 0.600664 | 0.695707 | 0.873045 | 0.833641 |
| LR | 2e-5 | 6 | 0.818291 | 0.010126 | 0.761970 | 0.027768 | 0.728644 | 0.772727 | 0.889290 | 0.655609 |
| LR | 3e-5 | 6 | 0.830325 | 0.009952 | 0.778211 | 0.020155 | 0.747143 | 0.786616 | 0.898917 | 0.618345 |
| Epochs | 3 | 9 | 0.784998 | 0.047795 | 0.701720 | 0.082267 | 0.656460 | 0.727946 | 0.881669 | 0.755818 |
| Epochs | 5 | 9 | 0.826715 | 0.010211 | 0.762884 | 0.036832 | 0.727841 | 0.775421 | 0.892499 | 0.649246 |

The full table, including per-row sample counts, is in
[`results/hyperparameter_sensitivity.csv`](results/hyperparameter_sensitivity.csv).

### 10.3 Five-epoch interaction tables

HardCons:

| λ \ LR | 1e-5 | 2e-5 | 3e-5 |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.815884 | 0.823105 | **0.841155** |
| 0.5 | 0.815884 | 0.830325 | 0.837545 |
| 1.0 | 0.815884 | 0.823105 | 0.837545 |

Weighted F1:

| λ \ LR | 1e-5 | 2e-5 | 3e-5 |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.729161 | 0.799360 | 0.775254 |
| 0.5 | 0.720818 | 0.779660 | 0.767143 |
| 1.0 | 0.707965 | 0.767838 | **0.818761** |

At five epochs, every λ benefits from moving above 1e-5. The two strongest
HardCons cells are λ=0.1 / 3e-5 and λ=0.5 / 2e-5; the strongest weighted-F1
cell is λ=1.0 / 3e-5. There is no λ value that is best on both metrics in every
cell, which is consistent with the small λ main effect.

### 10.4 Three-epoch interaction tables

HardCons:

| λ \ LR | 1e-5 | 2e-5 | 3e-5 |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.725632 | 0.801444 | 0.815884 |
| 0.5 | 0.722022 | 0.812274 | 0.826715 |
| 1.0 | 0.718412 | 0.819495 | 0.823105 |

Weighted F1:

| λ \ LR | 1e-5 | 2e-5 | 3e-5 |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.596540 | 0.719242 | 0.765884 |
| 0.5 | 0.594747 | 0.760557 | 0.772309 |
| 1.0 | 0.591127 | 0.745166 | 0.769912 |

The shorter schedule is uniformly weaker, especially at 1e-5, where the model
is still far from convergence after three epochs.

### 10.5 Checkpoint-tie behaviour

Two runs share the same recorded HardCons (0.837545):
rank 2 (λ=1.0, 3e-5, 5 epochs) and rank 3 (λ=0.5, 3e-5, 5 epochs). Rank 3 was
retained at epoch 2, where weighted F1 was 0.767143. Its later epochs reached
comparable printed HardCons but higher weighted F1 (0.7867 at epoch 3 and
0.8206 at epoch 5), yet they were not substituted because the within-run
selection rule requires a strict HardCons improvement. Rank 3 is therefore an
example of a run whose reported weighted F1 understates its later-epoch
classification quality. The same caveat applies to any run whose HardCons
plateaus early.

---

## 11. Learning curves and figures

The completed grid notebook produced five figures before its final analysis
cell failed:

| Figure | Content |
| :--- | :--- |
| `fig01_grid_search_comparison.png` | HardCons vs learning rate (colour = λ) and weighted F1 vs λ (colour = epochs) |
| `fig02_top_runs_learning_curves.png` | Train/dev loss and weighted F1/HardCons curves for the top three runs |
| `fig03_hardcons_heatmaps.png` | HardCons heatmaps for the 3-epoch and 5-epoch slices |
| `fig04_top10_comparison.png` | Side-by-side HardCons and weighted F1 for the top ten configurations |
| `fig05_hyperparameter_sensitivity.png` | Mean HardCons with standard-deviation error bars by learning rate and λ |

The reference single-run notebook contributes two source figures and one
derived re-plot:

| Figure | Content |
| :--- | :--- |
| `fig06_reference_run_training_curves.png` | Loss and metric curves for grid run #16's configuration |
| `fig07_reference_run_confusion_matrix_original.png` | Confusion matrix exactly as saved by the earlier notebook |
| `fig08_reference_run_confusion_matrix_corrected.png` | Re-plot of the same counts with gold rows and predicted columns |

All eight figures, with provenance and captions, are collected in
[`RESULTS_AND_FIGURES.md`](RESULTS_AND_FIGURES.md).

The learning curves show two distinct patterns:

- **Early HardCons peak (rank 1).** Dev loss and HardCons both peak at epoch 2,
  then degrade while train loss keeps falling. This is the signature of
  overfitting after the second epoch.
- **Late improvement (rank 2).** Weighted F1 and HardCons both improve through
  epoch 5, and dev loss is lowest at epoch 4. The retained epoch-5 checkpoint is
  not the minimum-dev-loss checkpoint, but it is the best-HardCons one.

---

## 12. Per-class analysis: reference run (not the grid winner)

> **Important separation.** The grid's HardCons-best run is rank 1
> (λ=0.1, lr=3e-5, 5 epochs). **No per-class metrics or confusion matrix were
> saved for that run.** The final analysis cell in the grid notebook failed with
> `KeyError: 'label'` while merging the dev frame with `dev_predictions.csv`,
> before it could plot or write the best-run confusion matrix and per-class CSV.
>
> The tables below belong to the earlier single-run notebook
> `deberta_C_track1_seed42_lam1`, whose configuration is identical to grid run
> **#16**: λ=1.0, lr=2e-5, 5 epochs, best epoch 3. Its metrics match grid run
> #16 at the retained epoch exactly. These are **not** the winning run's
> per-class results, and they must not be reported as such.

### 12.1 Why this run can be used for per-class analysis

Grid run #16 is `track1_C_lam1_lr2e-05_ep5_bs16_seed42`. Its retained
checkpoint is epoch 3 with:

| Metric | Grid run #16 | Reference single run |
| :--- | ---: | ---: |
| Dev loss | 0.644653 | 0.644653 |
| Weighted F1 | 0.767838 | 0.767838 |
| Macro F1 | 0.736392 | 0.736392 |
| Accuracy | 0.777273 | 0.777273 |
| SoftCons | 0.884477 | 0.884477 |
| HardCons | 0.823105 | 0.823105 |

The agreement is exact at six decimals. The single-run notebook is therefore a
valid source of saved per-class and confusion-matrix artifacts for that grid
configuration, and only for that configuration.

Per-epoch history of the reference run:

| Epoch | Train loss | Dev loss | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.328337 | 1.096652 | 0.548256 | 0.489952 | 0.603030 | 0.718412 | 0.592058 |
| 2 | 0.899783 | 0.716877 | 0.715396 | 0.677375 | 0.727273 | 0.898917 | 0.783394 |
| 3 | 0.576191 | 0.644653 | 0.767838 | 0.736392 | 0.777273 | 0.884477 | **0.823105** |
| 4 | 0.445090 | 0.612733 | 0.786910 | 0.762620 | 0.786364 | 0.873646 | 0.805054 |
| 5 | 0.360753 | 0.604488 | 0.800995 | 0.776479 | 0.801515 | 0.873646 | 0.819495 |

The retained checkpoint is epoch 3, where HardCons peaks at 0.823105. Weighted
F1 continues to improve through epoch 5, which is the same HardCons/F1 pattern
seen in several grid runs.

### 12.2 Per-class metrics (reference run, epoch 3)

| Label | Support | Predicted | TP | FP | FN | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 174 | 172 | 133 | 39 | 41 | 0.773256 | 0.764368 | 0.768786 |
| `FORWARD_ENTAILMENT` | 190 | 206 | 171 | 35 | 19 | 0.830097 | 0.900000 | 0.863636 |
| `BACKWARD_ENTAILMENT` | 190 | 210 | 166 | 44 | 24 | 0.790476 | 0.873684 | 0.830000 |
| `NEGATIVE_OTHER` | 106 | 72 | 43 | 29 | 63 | 0.597222 | 0.405660 | 0.483146 |

Source: [`results/reference_run_per_class_metrics.csv`](results/reference_run_per_class_metrics.csv).

Forward entailment is the strongest class (F1 0.8636, recall 0.9000).
`NEGATIVE_OTHER` is clearly the weakest (F1 0.4831): only 43 of 106 instances
are found, and the model predicts that label for just 72 instances.

### 12.3 Confusion matrix (reference run, epoch 3)

Gold rows by predicted columns:

| Gold \ Predicted | `EQUIVALENCE` | `FORWARD` | `BACKWARD` | `NEGATIVE_OTHER` | Row total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | **133** | 13 | 11 | 17 | 174 |
| `FORWARD_ENTAILMENT` | 10 | **171** | 3 | 6 | 190 |
| `BACKWARD_ENTAILMENT` | 13 | 5 | **166** | 6 | 190 |
| `NEGATIVE_OTHER` | 16 | 17 | 30 | **43** | 106 |
| Column total | 172 | 206 | 210 | 72 | 660 |

Source: [`results/reference_run_confusion_matrix.csv`](results/reference_run_confusion_matrix.csv).

The matrix is consistent with the per-class table: row sums equal supports,
column sums equal predicted counts, and diagonal entries equal the true
positives. The largest off-diagonal cell is `NEGATIVE_OTHER` predicted as
`BACKWARD_ENTAILMENT` (30 instances), followed by 17
`NEGATIVE_OTHER` → `FORWARD_ENTAILMENT` and 16
`NEGATIVE_OTHER` → `EQUIVALENCE`. The reverse direction also contributes:
17 `EQUIVALENCE` instances are predicted as `NEGATIVE_OTHER`, and 13
`EQUIVALENCE` as `FORWARD_ENTAILMENT`.

### 12.4 Consistency diagnostics (reference run, epoch 3)

| Quantity | Count | Rate |
| :--- | ---: | ---: |
| Reversible dev pairs | 277 | — |
| Soft-consistent pairs | 245 | 0.884477 |
| Hard-correct pairs | 228 | 0.823105 |

Source: [`results/reference_run_consistency.csv`](results/reference_run_consistency.csv).
SoftCons exceeds HardCons by 0.061372, i.e. 17 pairs are directionally
consistent without both labels being correct.

### 12.5 Artifact limitation for the grid winner

The grid notebook's final cell attempted to:

1. read the winner's `dev_predictions.csv` (columns `instance_id,label`),
2. merge it with `dev_df[['instance_id','label']]`,
3. plot `ConfusionMatrixDisplay` and write `best_run_per_class_metrics.csv`.

The merge produced `label_x` and `label_y`, so the subsequent
`comparison['label']` access raised `KeyError: 'label'`. The failure occurred
after the four additional figures had been generated. Consequently:

- `best_confusion_matrix.png` was not produced by this run.
- `best_run_per_class_metrics.csv` was not produced by this run.
- The per-run `history.csv`, `dev_predictions.csv`, `scores/`, and
  `run_summary.json` for rank 1 were written before this cell and are
  unaffected on Drive.

No attempt was made to reconstruct the winner's per-class table from the
reference run or to infer missing cells. Doing so would misattribute metrics.

---

## 13. Observations and conclusions

1. **Learning rate is the dominant factor.** Mean HardCons rises from 0.7690 at
   1e-5 to 0.8183 at 2e-5 and 0.8303 at 3e-5. Mean weighted F1 follows the same
   order: 0.6567, 0.7620, 0.7782. The low-learning-rate runs are also much more
   variable (HardCons std 0.0515 vs 0.0100–0.0101 at the two higher rates).
2. **Five epochs are better than three.** Mean HardCons is 0.7850 for 3 epochs
   and 0.8267 for 5 epochs; mean weighted F1 is 0.7017 vs 0.7629. The gap is
   largest at 1e-5, where three epochs leave the model under-trained.
3. **λ has a small marginal effect.** Mean HardCons is 0.8039, 0.8075, and
   0.8063 for λ=0.1, 0.5, and 1.0; mean weighted F1 is 0.7309, 0.7325, and
   0.7335. No monotonic trend is visible. The best individual run uses λ=0.1,
   while the best-F1 run uses λ=1.0, so the interaction with learning rate and
   schedule matters more than λ alone.
4. **The best HardCons and best F1 runs are different.** Rank 1 gives the
   highest HardCons (0.8412) but a weighted F1 of 0.7753. Rank 2 gives the
   highest weighted F1 (0.8188), macro F1 (0.7950), accuracy (0.8197), and the
   lowest dev loss (0.6038), with HardCons 0.8375. The trade-off is real but
   small on the consistency axis and larger on classification.
5. **Early stopping is not the cause of the rank-1 result.** Rank 1's retained
   epoch is 2 because HardCons peaks there; the run continued to epoch 5 and its
   train loss kept falling. Training was not truncated: the checkpoint was
   selected early, but the run itself completed all five epochs.
6. **HardCons is not a proxy for F1.** Rank 3 (λ=0.5, 3e-5, 5 epochs) is a clear
   example: its retained epoch-2 checkpoint has weighted F1 0.7671, while its
   epoch-5 checkpoint reaches 0.8206 with the same printed HardCons. The
   strict-improvement checkpoint rule preserves the earlier checkpoint.
7. **Class imbalance remains the main classification weakness.** In the only
   saved per-class analysis (reference run, not the winner), `NEGATIVE_OTHER`
   has recall 0.4057 and F1 0.4831, while both entailment directions exceed
   0.83 F1. The dominant error is `NEGATIVE_OTHER` → `BACKWARD_ENTAILMENT`.
8. **Consistency is high but not saturated.** The best SoftCons is 0.9242
   (rank 1); the best HardCons is 0.8412 (rank 1). Even the strongest run leaves
   roughly 16% of reversible dev pairs not exactly correct in both directions.

---

## 14. Limitations and known issues

- **Missing winner per-class artifacts.** As detailed in Section 12.5, the grid
  notebook failed before writing the winner's confusion matrix and per-class
  CSV. Only aggregate metrics exist for rank 1.
- **Grid artifacts are not in the repository.** The 18 run directories,
  `grid_search_results.csv`, per-run `history.csv`, `dev_predictions.csv`,
  `scores/`, and `best_model.pt` files live on Google Drive under
  `MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/grid_search_track1/`. This
  repository contains the extracted tables and figures, not the checkpoints.
- **Single seed.** Every run used seed 42. The reported standard deviations
  measure configuration spread, not run-to-run seed variance. No claim of
  statistical significance is made.
- **Narrow grid.** λ has only three values, the learning rate has three values,
  and the schedule has two lengths. The grid cannot resolve finer optima or
  interactions beyond the tested cells.
- **Confusion-matrix orientation in the original reference figure.** The saved
  figure's counts are arranged as predicted rows by gold columns, while the axis
  labels state gold rows and predicted columns. This follows from constructing a
  DataFrame directly from the nested `{gold: {predicted: count}}` dictionary.
  [`fig08`](figures/fig08_reference_run_confusion_matrix_corrected.png) re-plots
  the same counts in the conventional orientation. No inference was rerun.
- **Grid results are not appended to `experiments/experiment_log.csv`.** The
  grid notebook imports `append_experiment_row` but never calls it; the
  repository log contains only the two baseline rows. The grid results are
  persisted in the Drive sweep directory and in the extracted files here.
- **One earlier 30-epoch run is outside the grid.** It is documented separately
  in Appendix A and is not part of the 18-run comparison.

---

## 15. Reproduction

### 15.1 Environment

Local (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install sentencepiece==0.2.0
```

Install the PyTorch build appropriate for the machine. The recorded grid run
used a Colab Tesla T4 with PyTorch 2.14.1+cu130 and fp32.

### 15.2 Data and scorer

The commands below assume the repository root is the working directory and that
`final_data/` and `evaluation_functions/` are present:

```text
final_data/train/dico_nli_train_track1_reference.csv
final_data/dev/dico_nli_dev_track1_reference.csv
```

### 15.3 Grid notebook

Open `notebooks/DiCoNLI_DeBERTa_Grid_Search_Colab.ipynb` in Google Colab:

1. Select a T4 GPU runtime.
2. Provide the `GITHUB_TOKEN` Colab secret used by the setup cell.
3. Run the setup, dependency, environment, and configuration cells in order.
4. Run the tokenization and grouped-dataset cells.
5. Run the grid-search cell. It executes all 18 configurations and writes each
   run directory plus `grid_search_results.csv` under
   `MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/grid_search_track1/`.
6. Run the results cell for the ranking and the first comparison figure.

The final analysis cell in the saved notebook is known to fail at the
best-run confusion-matrix merge (Section 12.5). The four figures before that
failure are reproducible; the two missing best-run artifacts are not.

### 15.4 Single-run CLI alternative

For a single configuration without the notebook:

```powershell
python -m models.train_deberta `
  --method C `
  --lam 1.0 `
  --lr 2e-5 `
  --epochs 5 `
  --batch_size 16 `
  --seed 42 `
  --train final_data/train/dico_nli_train_track1_reference.csv `
  --dev final_data/dev/dico_nli_dev_track1_reference.csv `
  --out_dir experiments/deberta_C_lam1.0_track1_seed42
```

Check the current CLI help before running if flags differ:

```powershell
python -m models.train_deberta --help
```

### 15.5 Baselines

```powershell
python -m baselines.run_baseline --seed 42
```

This writes `experiments/baselines/majority_seed42/` and
`experiments/baselines/tfidf_pair_lr_seed42/`, each with `dev_predictions.csv`
and `scores/`.

### 15.6 Verification

The generated documentation data can be checked against the notebooks with the
procedure in [`RESULTS_AND_FIGURES.md`](RESULTS_AND_FIGURES.md). In short:

- 18 unique run names, all method C, seed 42, batch size 16;
- exactly 72 per-epoch records, with 3 or 5 epochs per run as configured;
- rank 1 and rank 2 matched against the parsed results table;
- reference run #16 metrics matched at the retained epoch 3;
- confusion-matrix row sums, column sums, and diagonal matched to the per-class
  table;
- every extracted PNG opened and validated.

---

## Appendix A. Earlier 30-epoch exploratory run (outside the grid)

An earlier exploratory run used the same backbone, method C, seed 42, and
λ=1.0, but trained for 30 epochs at lr=1e-5. The earlier README recorded:

| Quantity | Value |
| :--- | ---: |
| Learning rate | 1e-5 |
| Epochs | 30 |
| Weighted F1 | 0.7971 |
| Macro F1 | 0.7697 |
| Accuracy | 0.8030 |
| SoftCons | 0.9134 |
| HardCons | 0.8484 |

**Provenance caveat.** This entry is not present in the repository's current
`experiments/experiment_log.csv`, nor in the saved grid outputs. It was reported
in the earlier README from the Drive experiment log, and its checkpoint,
`history.csv`, and scores are not part of this repository. It is included here
only to keep the record separate from the 18-run grid. It must not be compared
as if it were a grid cell: its 30-epoch schedule is outside the tested
{3, 5} range, and its artifacts have not been re-verified in this documentation
pass. Its HardCons (0.8484) is higher than the grid's best (0.841155), but that
comparison is confounded by the much longer schedule and by the missing
artifacts.

## Appendix B. Baseline context

The repository's saved baseline results for the same dev split are:

| System | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority_seed42` | 0.128699 | 0.111765 | 0.287879 | 0.000000 | 0.000000 |
| `tfidf_pair_lr_seed42` | 0.549495 | 0.525982 | 0.554545 | 0.833935 | 0.577617 |

Relative to `tfidf_pair_lr_seed42`, the grid's HardCons-best run improves
weighted F1 by 0.225759, macro F1 by 0.218344, accuracy by 0.230303, SoftCons
by 0.090253, and HardCons by 0.263538. The F1-best run improves weighted F1 by
0.269266, macro F1 by 0.268988, accuracy by 0.265152, SoftCons by 0.054152, and
HardCons by 0.259928.

Baseline sources: `experiments/baselines/majority_seed42/scores/scores.json` and
`experiments/baselines/tfidf_pair_lr_seed42/scores/scores.json`.

## Appendix C. Derived file manifest

| File | Content |
| :--- | :--- |
| [`results/all_runs_results.csv`](results/all_runs_results.csv) | 18-run ranked results with full run names |
| [`results/grid_configurations.csv`](results/grid_configurations.csv) | The 18 grid entries |
| [`results/sweep_track1_grid.yaml`](results/sweep_track1_grid.yaml) | YAML mirror of the grid configuration |
| [`results/per_epoch_training_log.csv`](results/per_epoch_training_log.csv) | 72 per-epoch records |
| [`results/hyperparameter_sensitivity.csv`](results/hyperparameter_sensitivity.csv) | Main-effect aggregates |
| [`results/best_run_summary.json`](results/best_run_summary.json) | Winner and F1-best summaries |
| [`results/reference_run_history.csv`](results/reference_run_history.csv) | Reference run #16 per-epoch history |
| [`results/reference_run_per_class_metrics.csv`](results/reference_run_per_class_metrics.csv) | Reference run #16 per-class metrics |
| [`results/reference_run_confusion_matrix.csv`](results/reference_run_confusion_matrix.csv) | Reference run #16 confusion matrix, gold rows |
| [`results/reference_run_consistency.csv`](results/reference_run_consistency.csv) | Reference run #16 pair diagnostics |
| [`results/environment.txt`](results/environment.txt) | Recorded environment notes |
