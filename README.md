# SemEval-2027 Task 2: DiCo-NLI — Track 1

## Project overview

This repository contains the Track 1 (English) work for SemEval-2027 Task 2,
DiCo-NLI. The main completed experiment is an **18-run DeBERTa grid search**
using Method C (both directions per reciprocal pair with a consistency loss).

- **Task:** four-way directional natural-language inference with reciprocal
  consistency.
- **Model:** `microsoft/mdeberta-v3-base` cross-encoder, fp32.
- **Search space:** λ ∈ {0.1, 0.5, 1.0} × learning rate ∈ {1e-5, 2e-5, 3e-5}
  × epochs ∈ {3, 5}.
- **Selection rule:** highest dev HardCons, then highest weighted F1, then
  lowest dev loss.

The full experiment write-up is in
[`docs/experiments/grid_search_track1/EXPERIMENT_REPORT.md`](docs/experiments/grid_search_track1/EXPERIMENT_REPORT.md).
The figure and artifact guide is in
[`docs/experiments/grid_search_track1/RESULTS_AND_FIGURES.md`](docs/experiments/grid_search_track1/RESULTS_AND_FIGURES.md).

## Task and labels

Track 1 instances consist of two sentences (`text1`, `text2`) and one of four
directional labels:

| Label | Meaning |
| :--- | :--- |
| `EQUIVALENCE` | The sentences are equivalent |
| `FORWARD_ENTAILMENT` | `text1` entails `text2` |
| `BACKWARD_ENTAILMENT` | `text2` entails `text1` |
| `NEGATIVE_OTHER` | Neither entailment direction holds |

Evaluation covers both instance-level classification (weighted F1, macro F1,
accuracy) and pair-level directional consistency (SoftCons, HardCons).
Reciprocal pairs are linked by `reverse_pair_id`; forward and backward labels
swap under reversal.

## Headline results

All rows use seed 42, batch size 16 groups, and maximum sequence length 128.

| Role | Configuration | Best epoch | Dev loss | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Best dev HardCons** | λ=0.1, lr=3e-5, 5 epochs | 2 | 0.626057 | 0.775254 | 0.744326 | 0.784848 | 0.924188 | **0.841155** |
| **Best weighted F1** | λ=1.0, lr=3e-5, 5 epochs | 5 | **0.603821** | **0.818761** | **0.794970** | **0.819697** | 0.888087 | 0.837545 |

The grid's ranking rule places the first configuration highest because it has the
best dev HardCons. The second configuration is the best on weighted F1, macro F1,
accuracy, and dev loss, but is 0.003610 lower on HardCons and 0.036101 lower on
SoftCons. The two are different operating points; neither dominates the other on
every metric.

## Dataset

| Split | Rows | Source |
| :--- | ---: | :--- |
| Train | 3,042 | `final_data/train/dico_nli_train_track1_reference.csv` |
| Dev | 660 | `final_data/dev/dico_nli_dev_track1_reference.csv` |

| Label | Train | Dev |
| :--- | ---: | ---: |
| `FORWARD_ENTAILMENT` | 881 | 190 |
| `BACKWARD_ENTAILMENT` | 881 | 190 |
| `EQUIVALENCE` | 802 | 174 |
| `NEGATIVE_OTHER` | 478 | 106 |

There are 1,282 reciprocal training pairs (2,564 rows) and 277 dev pairs
(554 rows). The remaining 478 train rows and 106 dev rows have no reverse ID and
are treated as unpaired. Under Method C this yields 1,760 training groups,
110 training batches, and 21 dev batches.

Preprocessing uses joint tokenization of `text1` and `text2` with
`max_length=128`, truncation, and dynamic padding. `reverse_pair_id` is used
only for grouping and is never a model feature.

## Method

The model is a `microsoft/mdeberta-v3-base` cross-encoder with a four-way
classification head (278,812,420 parameters as reported by the reference
notebook for the same backbone and head). Method C keeps both directions of each
reciprocal pair in the same group and minimizes:

```text
L = CE(logits, labels) + λ · mean_over_pairs( Σ_k ( p_x[k] − p_rev[π(k)] )² )
```

where `π` swaps `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` and leaves
`EQUIVALENCE` and `NEGATIVE_OTHER` unchanged.

Fixed optimization settings across all 18 runs:

| Setting | Value |
| :--- | :--- |
| Optimizer | AdamW |
| Schedule | Linear warmup (ratio 0.1), linear decay |
| Weight decay | 1e-5 |
| Gradient clipping | 1.0 |
| Gradient accumulation | 1 |
| Batch size | 16 groups |
| Eval batch size | 32 |
| Max length | 128 |
| Precision | fp32 |
| Early-stopping patience | 5 |
| Seed | 42 |

The best checkpoint within each run is selected by dev HardCons using a strict
improvement rule: the first epoch attaining the maximum is retained. No run
stopped early; all completed their assigned 3 or 5 epochs.

## Grid-search results

The full 18-row table is in
[`results/all_runs_results.csv`](docs/experiments/grid_search_track1/results/all_runs_results.csv);
the report contains the complete ranked table and per-epoch trajectories.

Top five runs:

| Rank | λ | LR | Epochs | Best ep. | Weighted F1 | HardCons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1 | 3e-5 | 5 | 2 | 0.775254 | 0.841155 |
| 2 | 1.0 | 3e-5 | 5 | 5 | 0.818761 | 0.837545 |
| 3 | 0.5 | 3e-5 | 5 | 2 | 0.767143 | 0.837545 |
| 4 | 0.5 | 2e-5 | 5 | 3 | 0.779660 | 0.830325 |
| 5 | 0.5 | 3e-5 | 3 | 2 | 0.772309 | 0.826715 |

Key patterns:

- **Learning rate dominates.** Mean HardCons is 0.7690 at 1e-5, 0.8183 at
  2e-5, and 0.8303 at 3e-5. Mean weighted F1 is 0.6567, 0.7620, and 0.7782.
- **Five epochs beat three.** Mean HardCons is 0.7850 for 3 epochs and 0.8267
  for 5; mean weighted F1 is 0.7017 vs 0.7629.
- **λ has a small marginal effect.** Mean HardCons is 0.8039, 0.8075, and
  0.8063 for λ=0.1, 0.5, and 1.0. The interaction with learning rate and
  schedule matters more than λ alone.
- **HardCons and F1 trade off.** The winner by HardCons is not the winner by
  weighted F1, and a strict checkpoint rule can retain an earlier epoch whose
  later epochs have higher F1 at the same printed HardCons.

![Grid comparison](docs/experiments/grid_search_track1/figures/fig01_grid_search_comparison.png)

![Top-three learning curves](docs/experiments/grid_search_track1/figures/fig02_top_runs_learning_curves.png)

More figures, including HardCons heatmaps, the top-ten comparison, and the
sensitivity plot, are in
[`RESULTS_AND_FIGURES.md`](docs/experiments/grid_search_track1/RESULTS_AND_FIGURES.md).

## Per-class analysis (reference run, not the grid winner)

The grid notebook's final analysis cell failed with `KeyError: 'label'` before
it could save the winner's confusion matrix and per-class metrics. The only
saved per-class artifacts belong to the earlier single run
`deberta_C_track1_seed42_lam1`, whose configuration is identical to grid run
**#16** (λ=1.0, lr=2e-5, 5 epochs). Its metrics match grid run #16 at the
retained epoch 3 exactly. **These are not the winner's metrics.**

| Label | Support | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 174 | 0.773256 | 0.764368 | 0.768786 |
| `FORWARD_ENTAILMENT` | 190 | 0.830097 | 0.900000 | 0.863636 |
| `BACKWARD_ENTAILMENT` | 190 | 0.790476 | 0.873684 | 0.830000 |
| `NEGATIVE_OTHER` | 106 | 0.597222 | 0.405660 | 0.483146 |

The main weakness is `NEGATIVE_OTHER`; forward and backward entailment are
strong. The full confusion matrix and consistency diagnostics are in the
report. The winner's per-class breakdown is documented as unavailable rather
than reconstructed.

## Baselines

Track 1 dev results for seed 42:

| System | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority` | 0.128699 | 0.111765 | 0.287879 | 0.000000 | 0.000000 |
| `tfidf_pair_lr` | 0.549495 | 0.525982 | 0.554545 | 0.833935 | 0.577617 |
| Best grid HardCons | 0.775254 | 0.744326 | 0.784848 | 0.924188 | 0.841155 |
| Best grid weighted F1 | 0.818761 | 0.794970 | 0.819697 | 0.888087 | 0.837545 |

## Environment setup (local, PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the PyTorch build that matches the machine. For CUDA 12.1:

```powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only smoke tests:

```powershell
python -m pip install torch==2.4.1
```

`mDeBERTa-v3` also requires `sentencepiece`:

```powershell
python -m pip install sentencepiece==0.2.0
```

The recorded grid run used a Google Colab Tesla T4 with PyTorch 2.14.1+cu130
and fp32. The declared Colab pins were `transformers==4.48.3`,
`sentencepiece==0.2.0`, and `seaborn>=0.13`; the `sentencepiece` wheel failed to
build on the first attempt, after which the notebook used the documented
fallback install. See
[`results/environment.txt`](docs/experiments/grid_search_track1/results/environment.txt).

## Reproducing the experiments

### 1. Baselines

```powershell
python -m baselines.run_baseline --seed 42
```

This writes:

- `experiments/baselines/majority_seed42/dev_predictions.csv` + `scores/`
- `experiments/baselines/tfidf_pair_lr_seed42/dev_predictions.csv` + `scores/`

### 2. Single DeBERTa run

Use `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` for the interactive version, or the
CLI:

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

Check `python -m models.train_deberta --help` for the current flags.

### 3. Full 18-run grid

Open `notebooks/DiCoNLI_DeBERTa_Grid_Search_Colab.ipynb` in Google Colab:

1. Select a T4 GPU runtime.
2. Add a Colab secret named `GITHUB_TOKEN` with read access to the repository;
   the setup cell uses it to clone or update `/content`.
3. Run the cells top to bottom through the configuration and dataset cells.
4. Run the grid-search cell. It executes all 18 configurations and writes each
   run directory plus `grid_search_results.csv` under
   `MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/grid_search_track1/`.
5. Run the results cell for the ranking and comparison figure.

The final analysis cell in the saved notebook is known to fail at the
best-run confusion-matrix merge; its four preceding figures are reproducible.
The missing artifacts are documented in
[`RESULTS_AND_FIGURES.md`](docs/experiments/grid_search_track1/RESULTS_AND_FIGURES.md).

### Expected outputs

| Entry point | Output |
| :--- | :--- |
| `baselines/run_baseline.py` | `experiments/baselines/<system>_seed<seed>/dev_predictions.csv`, `scores/` |
| `models/train_deberta.py` | `--out_dir/config.json`, `dev_predictions.csv`, `scores/`, optional `model.pt` |
| `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | Per-run `history.csv`, `dev_predictions.csv`, `scores/`, `best_model.pt`, `notebook_config.json`, `run_summary.md`, plots |
| `notebooks/DiCoNLI_DeBERTa_Grid_Search_Colab.ipynb` | 18 run directories plus `grid_search_results.csv` under the Drive sweep root |

`dev_predictions.csv` always has exactly `instance_id,label`, with no duplicate
IDs.

## Project structure

```text
.
├── baselines/                  # Majority and TF-IDF pair baselines
├── common/                     # Data loading, seeding, logging helpers
├── configs/                    # Sweep YAML written by the grid notebook
├── docs/
│   ├── experiments/
│   │   └── grid_search_track1/
│   │       ├── EXPERIMENT_REPORT.md
│   │       ├── RESULTS_AND_FIGURES.md
│   │       ├── figures/        # 8 documented figures
│   │       └── results/        # Derived CSVs, JSON, YAML, environment notes
│   └── images/                 # Original single-run notebook PNGs
├── evaluation_functions/       # Official scorer
├── experiments/                # Saved baselines and local run outputs
├── final_data/                 # Track 1 train/dev reference and participant files
├── models/
│   └── train_deberta.py        # DeBERTa training CLI (methods A/B/C)
├── notebooks/
│   ├── DiCoNLI_DeBERTa_Colab.ipynb
│   └── DiCoNLI_DeBERTa_Grid_Search_Colab.ipynb
├── starter_kit/                # Official starter kit (read-only input)
├── tests/                      # Unit tests for data, output format, and masking
├── trial_data/                 # Trial data and track definitions
├── requirements.txt
└── requirements-colab.txt
```

## Documentation and known limitations

- Full experiment report:
  [`EXPERIMENT_REPORT.md`](docs/experiments/grid_search_track1/EXPERIMENT_REPORT.md)
- Results, figures, provenance, and verification:
  [`RESULTS_AND_FIGURES.md`](docs/experiments/grid_search_track1/RESULTS_AND_FIGURES.md)
- The winner's per-class metrics and confusion matrix are missing because the
  grid notebook's final analysis cell failed with `KeyError: 'label'`. They are
  not reconstructed from another run.
- Grid run directories and checkpoints are stored on Google Drive, not in this
  repository. The repository contains the extracted tables and figures.
- Every grid run used seed 42; no seed-variance estimate is available.
- The grid covers only three λ values, three learning rates, and two schedule
  lengths.
- An earlier 30-epoch exploratory run is documented separately in Appendix A of
  the experiment report. It is outside the 18-run grid, and its artifacts are
  not present in this repository.
- `experiments/experiment_log.csv` contains the two baseline rows; the grid
  notebook does not append its runs to that log.

## Individual contributions

| Name | Contribution |
| :--- | :--- |
| TODO | TODO |

## AI tool use declaration

The code, tests, and documentation in this repository were developed with the
help of an AI coding assistant (opencode). The team is responsible for reviewing
the code and verifying all reported results.
