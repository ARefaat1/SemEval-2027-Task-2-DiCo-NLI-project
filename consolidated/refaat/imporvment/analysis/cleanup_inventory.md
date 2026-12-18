# Cleanup inventory (Checkpoint A)

Scope: every existing Python file, notebook, and configuration file outside
`starter_kit/`, `evaluation_functions/`, `final_data/`, `trial_data/`, and
`experiments/`. No file with results in `experiments/` is marked `DELETE`.

| file | purpose in one sentence | status | reason | torch imported at module level? |
|---|---|---|---|---|
| `.gitignore` | Defines ignored cache, environment, and checkpoint files. | REWRITE | Expanded ignore rules while preserving all result CSV/JSON/scores files. | no |
| `requirements.txt` | Pins local non-torch dependencies. | REWRITE | Adds PyYAML, sentencepiece, and the protobuf range verified in the local venv. | no |
| `requirements-colab.txt` | Lists older Colab-only dependency pins. | ARCHIVE | Replaced by explicit installs in `00_setup_colab.ipynb`. | no |
| `README.md` | Documents project setup, training, and results. | REWRITE | Describes the new `src/` layout, notebooks, baseline, and final-epoch rule. | no |
| `common/__init__.py` | Marks `common/` as a Python package. | ARCHIVE | The package is replaced by `src/`. | no |
| `common/data.py` | Loads Track 1 CSVs and defines label/reversal constants. | ARCHIVE | Superseded by `src/data.py`. | no |
| `common/logging_utils.py` | Appends experiment rows using a fixed schema. | ARCHIVE | Replaced by strict append-only `src/results_log.py`. | no |
| `common/seeds.py` | Seeds Python, NumPy, and optionally torch. | ARCHIVE | Ported to `src/seeds.py` with the same optional import. | no |
| `configs/__init__.py` | Marks `configs/` as a Python package. | ARCHIVE | `configs/` becomes a YAML-only directory. | no |
| `configs/grid_utils.py` | Implements old naming, hashing, grid I/O, logging, and scorer helpers. | ARCHIVE | Split into `src/naming.py`, `src/grid.py`, `src/results_log.py`, and `src/scoring.py`. | no |
| `configs/run_trial.py` | Suppresses the old log and calls `models.train_deberta`. | ARCHIVE | Replaced by `python -m src.train` through `src/cli.py`. | no, indirect through `models.train_deberta` |
| `configs/sweep_track1_grid.yaml` | Defines the 18 pre-registered Track 1 method-C trials. | KEEP | Trial values are unchanged; runtime status is updated by notebook 02. | no |
| `models/train_deberta.py` | Old monolithic DeBERTa training, evaluation, and scoring script. | ARCHIVE | Replaced by `src/model.py`, `src/train.py`, and `src/scoring.py`; source of the loss formula. | yes |
| `baselines/run_baseline.py` | Runs majority and TF-IDF pair LR baselines. | REWRITE | Uses `src/` helpers while preserving the original features and expected scores. | no |
| `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | Old interactive training notebook with best-checkpoint selection. | ARCHIVE | Superseded by notebooks 00 and 01; it selects by a dev metric. | yes, in code cells |
| `notebooks/grid_search_track1.ipynb` | Old sequential grid driver and plotting notebook. | ARCHIVE | Superseded by notebooks 02 and 03. | yes, in code cells |
| `tests/test_data.py` | Tests old `common.data` loading and reciprocity. | REWRITE | Retargeted to `src.data`. | no |
| `tests/test_final_epoch_reporting.py` | Tests the old `fit_and_report` path. | ARCHIVE | Replaced by `tests/test_final_epoch.py`. | yes |
| `tests/test_grid_utils.py` | Tests old grid naming, hashing, and trial order. | ARCHIVE | Replaced by `tests/test_naming.py`. | no |
| `tests/test_output_format.py` | Tests the old `write_predictions` helper. | ARCHIVE | Prediction contract is covered by the new final-epoch test. | no, indirect through old trainer |
| `tests/test_train_masking.py` | Tests the old consistency loss and masking. | ARCHIVE | Replaced by `tests/test_loss.py`. | yes |
| `analysis/research_log.md` | Records dated decisions and experiment status. | KEEP | Existing content is preserved and one dated entry is appended. | no |
| `analysis/paper_draft_notes.md` | Holds paper-writing notes. | KEEP | Existing analysis content is out of cleanup scope. | no |
| `analysis/documentation_audit.md` | Holds the documentation audit. | KEEP | Existing analysis content is out of cleanup scope. | no |

## New files

| file | purpose | torch at module level? |
|---|---|---|
| `src/__init__.py` | Marks the shared package. | no |
| `src/config.py` | Repository paths, labels, defaults, scorer timeout. | no |
| `src/data.py` | Track 1 loading and reciprocal-link validation. | no |
| `src/naming.py` | Run names and six-character configuration hashes. | no |
| `src/seeds.py` | Seeds Python/NumPy and optionally torch. | no, torch imported inside the function |
| `src/model.py` | Tokenizer, model, and consistency loss. | yes, by design |
| `src/scoring.py` | Official-scorer subprocess wrapper and reader. | no |
| `src/results_log.py` | Strict append-only experiment log. | no |
| `src/grid.py` | Grid YAML load/write and run-folder helpers. | no |
| `src/cli.py` | `python -m src.cli` argument parsing with a deferred torch import. | no |
| `src/train.py` | Final-epoch training and reporting. | yes, by design |
| `tests/test_naming.py` | Naming, dot-free names, A/B lam forcing, hash stability. | no |
| `tests/test_loss.py` | Consistency-loss equivalence and mask semantics. | yes |
| `tests/test_final_epoch.py` | Final-epoch predictions, config, and status. | yes |
| `pytest.ini` | Default test selection. | no |
| `tests/test_grid.py` | Pins the 18 grid trial values and byte-identical YAML round trip. | no |
| `conftest.py` | Ignores the four superseded legacy test modules. | no |
| `notebooks/00_setup_colab.ipynb` | Colab setup and runtime checks. | yes, in cells |
| `notebooks/01_smoke_test_colab.ipynb` | 32-row smoke run. | no, subprocess only |
| `notebooks/02_grid_search_colab.ipynb` | Sequential 18-trial sweep. | no, subprocess only |
| `notebooks/03_compare_results.ipynb` | Read-only results table. | no |
| `analysis/cleanup_inventory.md` | This inventory. | no |
| `analysis/archive_plan.md` | Proposed `-WhatIf` archive moves. | no |

Note: the notebooks import torch directly to print runtime/GPU information, as
requested. All training, tokenizer checks, and scorer calls still run through
`sys.executable` subprocesses with `cwd` set to the repository root.

## Notes

- The only existing run folders under `experiments/` are the two CPU baseline
  folders; no DeBERTa grid run folder exists in this checkout.
- The naming format is confirmed from `configs/grid_utils.py` and the grid
  trials. `tests/test_naming.py` uses the legacy literal
  `C-mdeb-t1-s42-lam0p1-lr1e5-e3-b16-G01` and skips the folder comparison until
  such a folder exists.
- `trial_data/baselines/` contains organizer-provided trial outputs, not runs
  from this repository. It is documented as provided data rather than moved
  into `experiments/`.
