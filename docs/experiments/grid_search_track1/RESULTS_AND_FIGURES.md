# Results and Figures — DeBERTa Track 1 Grid Search

This document is the artifact guide for the 18-run grid search documented in
[`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md). It lists every derived result
file and every figure, states where each came from, and records the verification
checks applied to them.

No training run was repeated for this documentation. The grid notebook was not
modified.

---

## 1. Artifact provenance

| Source | Role |
| :--- | :--- |
| `notebooks/DiCoNLI_DeBERTa_Grid_Search_Colab.ipynb` | Authoritative record of the completed 18-run grid, including the final results table, all 72 epoch summaries, and five embedded figures |
| `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | Earlier single-run notebook; source of the reference-run history, per-class metrics, consistency diagnostics, training curves, and confusion matrix for the grid-equivalent configuration #16 |
| `docs/images/DiCoNLI_DeBERTa_Colab/` | Saved PNGs from the earlier single-run notebook |
| `experiments/baselines/*/scores/scores.json` | Baseline metrics used in Appendix B of the report |

The grid notebook stores its run outputs on Google Drive under
`MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/grid_search_track1/`. Those
run directories are not part of this repository. The files in `results/` were
extracted from the notebook's embedded outputs so that the documentation is
self-contained.

---

## 2. Results files

| File | Rows | Content | Source |
| :--- | ---: | :--- | :--- |
| `results/all_runs_results.csv` | 18 | Ranked final results, one row per run | HTML table in grid notebook cell 20, plus a reconstructed `rank` column |
| `results/grid_configurations.csv` | 18 | Grid entries with generated run names | HTML table in grid notebook cell 8 |
| `results/sweep_track1_grid.yaml` | 18 entries | YAML mirror of the grid | Regenerated from the parsed configuration table |
| `results/per_epoch_training_log.csv` | 72 | Epoch, total epochs, train loss, dev loss, weighted F1, HardCons, epoch time | Streamed training output in grid notebook cell 18 |
| `results/hyperparameter_sensitivity.csv` | 8 | Mean and standard deviation by λ, learning rate, and epochs | Aggregated from `all_runs_results.csv` |
| `results/best_run_summary.json` | — | Winner and best-F1 run records | `all_runs_results.csv` |
| `results/reference_run_history.csv` | 5 | Reference run per-epoch history | HTML table in single-run notebook cell 22 |
| `results/reference_run_per_class_metrics.csv` | 4 | Reference run per-label precision, recall, F1, support, counts | HTML table in single-run notebook cell 28 |
| `results/reference_run_confusion_matrix.csv` | 4 × 4 | Reference run confusion matrix, gold rows by predicted columns | Saved reference-run figure, validated against the per-class table |
| `results/reference_run_consistency.csv` | 3 | Reversible pairs, soft-consistent pairs, hard-correct pairs | Printed output in single-run notebook cell 30 |
| `results/environment.txt` | — | Platform, GPU, PyTorch, dependency, and runtime notes | Notebook outputs and `requirements-colab.txt` |

### 2.1 How the tables were extracted

The grid notebook's final results table and the reference notebook's history and
per-class tables are pandas HTML displays. They were parsed by reading the
notebook JSON, joining each `text/html` output, stripping the index column, and
converting the metric columns to numeric values. The per-epoch log was parsed
from the line-oriented training stream with a regular expression matching:

```text
Epoch {epoch}/{total} | train_loss=... | dev_loss=... | weighted_f1=... | HardCons=... | time=...s
```

No value in `results/` was typed manually from the prose of this repository.

### 2.2 Verification checks

The extraction asserted, and the current files satisfy, the following:

- `all_runs_results.csv` has 18 rows with 18 unique run names.
- Every row has `method=C`, `seed=42`, and `batch_size=16`.
- The row order is exactly the notebook's sort by HardCons descending, weighted
  F1 descending, dev loss ascending.
- `grid_configurations.csv` has 18 unique run names, and its run-name set equals
  the results set.
- `per_epoch_training_log.csv` has 72 rows across 18 runs; each run has exactly
  3 or 5 epochs, matching its configuration.
- Rank 1 is `track1_C_lam0.1_lr3e-05_ep5_bs16_seed42` with HardCons 0.841155.
- The best weighted-F1 run is
  `track1_C_lam1_lr3e-05_ep5_bs16_seed42` with weighted F1 0.818761.
- Reference run #16 (`track1_C_lam1_lr2e-05_ep5_bs16_seed42`) matches the
  single-run history at epoch 3 on dev loss, weighted F1, macro F1, accuracy,
  SoftCons, and HardCons at six decimals.
- The confusion matrix satisfies, for every label:
  - row sum = support,
  - column sum = predicted count,
  - diagonal = true positive,
  - row off-diagonal sum = false negatives,
  - column off-diagonal sum = false positives.
- Every PNG opens as a valid image and is larger than 10 KB.

---

## 3. Figure gallery

All figures are stored in [`figures/`](figures/).

### Figure 1 — Grid comparison

![Grid search comparison](figures/fig01_grid_search_comparison.png)

**File:** `figures/fig01_grid_search_comparison.png`
**Source:** grid notebook cell 20 (first PNG output)
**Size:** 1390 × 489 px

The left panel plots dev HardCons against learning rate, with colour encoding λ.
The right panel plots dev weighted F1 against λ, with colour encoding epochs. The
left panel shows the strong learning-rate effect: the 1e-5 cluster sits near
0.72–0.82, while the 3e-5 cluster reaches the 0.82–0.84 range. The right panel
shows that the 5-epoch points (light colour) generally lie above the 3-epoch
points, and that the highest weighted F1 (0.8188) belongs to the λ=1.0, 3e-5,
5-epoch run.

### Figure 2 — Top-three learning curves

![Top-three learning curves](figures/fig02_top_runs_learning_curves.png)

**File:** `figures/fig02_top_runs_learning_curves.png`
**Source:** grid notebook cell 22 (first PNG output)
**Size:** 1589 × 490 px

Train and dev loss (left) and dev weighted F1 and HardCons (right) for the three
highest-ranked runs: λ=0.1/3e-5, λ=1.0/3e-5, and λ=0.5/3e-5, all with 5 epochs.
The left panel shows train loss falling throughout while dev loss flattens or
rises after epoch 2–4. The right panel shows the different selection behaviour:
the λ=0.1 run peaks on HardCons at epoch 2, while the λ=1.0 run improves through
epoch 5.

### Figure 3 — HardCons heatmaps

![HardCons heatmaps](figures/fig03_hardcons_heatmaps.png)

**File:** `figures/fig03_hardcons_heatmaps.png`
**Source:** grid notebook cell 22 (second PNG output)
**Size:** 1064 × 470 px

HardCons on a λ × learning-rate grid, separately for 3 epochs (left) and
5 epochs (right). The 5-epoch panel contains the grid maximum, 0.841 at λ=0.1
and lr=3e-5. All three λ rows are identical at lr=1e-5 (0.816), which reflects
the dominant learning-rate limitation at that rate.

### Figure 4 — Top-ten comparison

![Top-ten comparison](figures/fig04_top10_comparison.png)

**File:** `figures/fig04_top10_comparison.png`
**Source:** grid notebook cell 22 (third PNG output)
**Size:** 1189 × 590 px

Horizontal bars comparing HardCons and weighted F1 for the ten highest-ranked
configurations. The plot makes the divergence between the two metrics visible:
the top HardCons bar is not the top weighted-F1 bar, and several runs with
similar HardCons differ substantially in weighted F1.

### Figure 5 — Hyperparameter sensitivity

![Hyperparameter sensitivity](figures/fig05_hyperparameter_sensitivity.png)

**File:** `figures/fig05_hyperparameter_sensitivity.png`
**Source:** grid notebook cell 22 (fourth PNG output)
**Size:** 1290 × 489 px

Mean HardCons with standard-deviation error bars, grouped by learning rate
(left) and λ (right). The learning-rate panel shows a clear upward trend from
1e-5 to 3e-5 with much wider spread at 1e-5. The λ panel is essentially flat,
with overlapping error bars, which supports the small marginal λ effect reported
in the main document.

### Figure 6 — Reference run training curves

![Reference run training curves](figures/fig06_reference_run_training_curves.png)

**File:** `figures/fig06_reference_run_training_curves.png`
**Source:** single-run notebook cell 26; copied from
`docs/images/DiCoNLI_DeBERTa_Colab/training_curves.png`
**Size:** 1384 × 484 px

Training and dev loss and dev metrics for the earlier single run
`deberta_C_track1_seed42_lam1`, which is grid-equivalent to run #16
(λ=1.0, lr=2e-5, 5 epochs). This is **not** the grid winner. The curve shows the
retained epoch-3 checkpoint: HardCons peaks at 0.8231 at epoch 3 and declines at
epoch 4, while weighted F1 continues to rise to 0.8010 at epoch 5.

### Figure 7 — Reference run confusion matrix (original)

![Reference confusion matrix, original](figures/fig07_reference_run_confusion_matrix_original.png)

**File:** `figures/fig07_reference_run_confusion_matrix_original.png`
**Source:** single-run notebook cell 28; copied from
`docs/images/DiCoNLI_DeBERTa_Colab/confusion_matrix.png`
**Size:** 784 × 584 px

The figure exactly as saved by the earlier notebook, for reference run #16 at
epoch 3. The axis labels say "Gold label" on the rows and "Predicted label" on
the columns, but the counts are actually arranged as **predicted rows by gold
columns**. This is visible from the row and column totals: row sums are
172/206/210/72 (the predicted counts), while column sums are 174/190/190/106
(the supports). The cause is that the notebook builds a DataFrame directly from
the scorer's nested `{gold: {predicted: count}}` dictionary, which pandas treats
as columns keyed by gold label.

The figure is retained unchanged for provenance. It is not used as-is for
numeric interpretation.

### Figure 8 — Reference run confusion matrix (corrected orientation)

![Reference confusion matrix, corrected](figures/fig08_reference_run_confusion_matrix_corrected.png)

**File:** `figures/fig08_reference_run_confusion_matrix_corrected.png`
**Source:** re-plotted from the same saved counts; no inference rerun
**Size:** 1200 × 920 px

Conventional orientation: gold labels on rows, predicted labels on columns. The
counts are identical to Figure 7, transposed to match the axis semantics:

| Gold \ Predicted | `EQUIVALENCE` | `FORWARD` | `BACKWARD` | `NEGATIVE_OTHER` |
| :--- | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 133 | 13 | 11 | 17 |
| `FORWARD_ENTAILMENT` | 10 | 171 | 3 | 6 |
| `BACKWARD_ENTAILMENT` | 13 | 5 | 166 | 6 |
| `NEGATIVE_OTHER` | 16 | 17 | 30 | 43 |

Row sums equal the per-class supports (174/190/190/106), column sums equal the
predicted counts (172/206/210/72), and the diagonal equals the true positives
reported by the scorer. This matrix belongs to reference run #16, **not** to the
HardCons-best run.

---

## 4. Missing artifacts

The grid notebook's final analysis cell failed with `KeyError: 'label'` during
the merge that was meant to produce the winner's confusion matrix and per-class
metrics. The failure occurred after the four extra figures were generated. As a
result:

| Artifact | Status |
| :--- | :--- |
| `grid_search_comparison.png` | Present (Figure 1) |
| `top_runs_learning_curves.png` | Present (Figure 2) |
| `hardcons_heatmaps.png` | Present (Figure 3) |
| `top10_comparison.png` | Present (Figure 4) |
| `hyperparameter_sensitivity.png` | Present (Figure 5) |
| `best_confusion_matrix.png` | **Not produced** |
| `best_run_per_class_metrics.csv` | **Not produced** |

The winner's aggregate metrics are complete and are recorded in Section 8 of the
main report. Its per-class breakdown is unavailable and is not substituted with
the reference run's values.

---

## 5. Reference-run separation

The only saved per-class and confusion-matrix artifacts come from the earlier
single-run notebook. That run is grid-equivalent to run #16
(λ=1.0, lr=2e-5, 5 epochs), not to the grid winner. The two configurations are:

| Configuration | Role | Saved per-class artifacts? |
| :--- | :--- | :--- |
| λ=0.1, lr=3e-5, 5 epochs (rank 1) | Grid winner by HardCons | No |
| λ=1.0, lr=2e-5, 5 epochs (grid run #16) | Reference single run | Yes |

The exact match between the reference run and grid run #16 at epoch 3 is
documented in Section 12.1 of the main report. The match does not extend to any
other run.

---

## 6. Quick reference

| Need | File |
| :--- | :--- |
| Best configuration and trade-off | `EXPERIMENT_REPORT.md`, Sections 1 and 9 |
| All 18 runs | `results/all_runs_results.csv` |
| Per-epoch trajectories | `results/per_epoch_training_log.csv` |
| Hyperparameter main effects | `results/hyperparameter_sensitivity.csv` |
| Reference-run per-class metrics | `results/reference_run_per_class_metrics.csv` |
| Reference-run confusion matrix | `results/reference_run_confusion_matrix.csv` |
| Figures with captions | This document, Section 3 |
| Reproduction | `EXPERIMENT_REPORT.md`, Section 15 |
