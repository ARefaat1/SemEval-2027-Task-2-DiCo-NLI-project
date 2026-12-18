# SemEval-2027 Task 2: DiCo-NLI — Track 1

This repository runs the English Track 1 experiments for the DiCo-NLI task. It
contains a CPU baseline, a final-epoch DeBERTa training pipeline, and the
official scorer wrapper used by both. All model runs write predictions, scores,
a config, a training log, and a status file to one results folder.

## Repository layout

```text
src/                    Shared Track 1 code: config, data, naming, model, training, scoring
baselines/              CPU-only majority and TF-IDF pair logistic-regression baseline
notebooks/              Colab setup, smoke test, grid sweep, and result comparison
configs/                Pre-registered Track 1 grid YAML
tests/                  Fast local data/naming tests and torch-only loss/final-epoch tests
analysis/               Inventory, archive plan, research log, and paper notes
experiments/            All repository run outputs and experiment_log.csv
evaluation_functions/   Official read-only scorer
final_data/             Official read-only Track 1 train/dev data
trial_data/             Official read-only trial bundle, including provided trial baselines
starter_kit/            Official read-only starter kit and local virtual environment
docs/                   Documentation assets
```

## Local setup (Windows, PowerShell, no torch)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the local suite:

```powershell
python -m pytest
```

`pytest.ini` limits the default run to the four current test files. The four
superseded legacy test modules are listed in `conftest.py` and in
`analysis/archive_plan.md`; they stay untouched until the archive move is
applied.

Run the CPU baseline from the repository root:

```powershell
python -m baselines.run_baseline --seed 42
```

Without torch the two torch test files are skipped and the run reports
`11 passed, 3 skipped`. With the optional CPU torch install it reports
`15 passed, 1 skipped`; the remaining skip compares a run folder against the
legacy name and is skipped until such a folder exists.

`src/seeds.py` imports torch only inside `set_all_seeds`, so the baseline and
the local tests work without a torch installation.

## Optional local torch (CPU only)

Install torch only if you want the torch tests to run locally:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Do not install torch from the CUDA index on a machine without a CUDA GPU.

## Colab setup

1. Open `notebooks/00_setup_colab.ipynb`.
2. Set `BRANCH`, `RESULTS_ROOT`, `REPO_DIR`, and the options in the CONFIG cell.
3. Run the notebook from top to bottom.

No kernel restart is needed after the package install. Notebook `00` mounts
Drive, checks the T4, installs `protobuf>=5.29,<7` and `sentencepiece`, clones or
updates the repository, verifies the mDeBERTa tokenizer in a subprocess, checks
the Track 1 files, and sets `DICO_RESULTS_ROOT`.

## Reproducing the baseline

```powershell
python -m baselines.run_baseline --seed 42
```

Outputs:

- `experiments/baselines/majority_seed42/dev_predictions.csv`
- `experiments/baselines/majority_seed42/scores/scores.json`
- `experiments/baselines/majority_seed42/scores/scores.txt`
- `experiments/baselines/tfidf_pair_lr_seed42/dev_predictions.csv`
- `experiments/baselines/tfidf_pair_lr_seed42/scores/scores.json`
- `experiments/baselines/tfidf_pair_lr_seed42/scores/scores.txt`

Expected Track 1 dev results (seed 42):

| System | Weighted F1 | SoftCons | HardCons | Macro F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority` | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| `tfidf_pair_lr` | 0.5495 | 0.8339 | 0.5776 | 0.5260 | 0.5545 |

The baseline appends its rows to `experiments/experiment_log.csv` only after
the official scores exist. Existing rows are never rewritten.

## Reproducing the grid

Open `notebooks/02_grid_search_colab.ipynb`, set the CONFIG cell, and run the
sweep cell. It is sequential and resumes from the first trial whose YAML status
is `planned`. The YAML status and the presence of `scores/scores.txt` are the
source of truth.

Expected time per trial is **to be measured** until G01 finishes. The notebook
prints the measured mean and a rough estimate for the remaining trials.

## Results

Locally, results live under `experiments/`. On Colab, `DICO_RESULTS_ROOT`
points at a Drive folder, normally:

```text
MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/
```

Each completed run folder contains:

```text
config.json
train_log.txt
dev_predictions.csv
scores/scores.json
scores/scores.txt
run_status.json
```

`model.pt` is written only when `--save_model` is used. The shared log is
`experiments/experiment_log.csv`. It is append-only: no existing row is edited
or deleted. Smoke runs are written under `experiments/smoke/` and are not
comparison results.

`trial_data/baselines/` contains organizer-provided trial outputs, not
repository runs. The two historical notebook plots remain under
`docs/images/DiCoNLI_DeBERTa_Colab/` until the optional archive move in
`analysis/archive_plan.md` is applied.

## Reporting rule

The reported dev scores come from the **final epoch only**. There is no
best-epoch selection by dev HardCons, dev weighted F1, or any other dev metric.
The grid is a dev-only grid search; notebook `03` prints an inspection table and
does not promote a winner.

## Changing settings

- Data paths, labels, defaults, and the scorer timeout: `src/config.py`.
- One experiment's method, lambda, learning rate, epochs, batch size, seed,
  model, trial id, smoke limit, AMP, and save flag: the CONFIG cell in the
  relevant notebook, or the flags in `src/cli.py`.
- Grid trial values: `configs/sweep_track1_grid.yaml`. Do not change the 18
  pre-registered values.
- Run naming and hashing: `src/naming.py`.

## Individual contributions

| Member | Contribution |
| :--- | :--- |
| TBD | TBD |
| TBD | TBD |
| TBD | TBD |

## AI tool use declaration

TBD by the team: list which AI tools were used, for which parts of the work,
and how the outputs were verified. Do not leave this section implicit in the
final report.
