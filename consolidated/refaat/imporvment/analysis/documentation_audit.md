# Documentation Audit

Date: 2026-12-11

Scope: `README.md`, `analysis/`, `experiments/`, `notebooks/`, `docs/`, and the
read-only data/evaluation folders. The audit was performed by reading files
only. No existing numeric results were recomputed or changed. The four DeBERTa
rows later appended to `experiments/experiment_log.csv` were transcribed from
the notebook output; see the notes below.

## 1. Run inventory

| run_name | folder exists | config.json | dev_predictions.csv | scores.txt | in experiment_log.csv | complete |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `majority_seed42` | yes (`experiments/baselines/majority_seed42`) | no (baseline runner does not write one) | yes | yes | yes (row 2) | yes |
| `tfidf_pair_lr_seed42` | yes (`experiments/baselines/tfidf_pair_lr_seed42`) | no (baseline runner does not write one) | yes | yes | yes (row 3) | yes |
| `deberta_C_track1_seed42_lam1` (2026-12-10T16:49:57, 3 epochs) | no | no | no | no | yes (row 4; transcribed from notebook output) | no |
| `deberta_C_track1_seed42_lam1` (2026-12-10T17:14:16, 5 epochs) | no | no | no | no | yes (row 5; transcribed from notebook output) | no |
| `deberta_C_track1_seed42_lam1` (2026-12-10T17:29:35, 30 epochs) | no | no | no | no | yes (row 6; transcribed from notebook output) | no |
| `deberta_C_track1_seed42_lam1` (2026-12-10T17:41:27, 5 epochs) | no | no | no | no | yes (row 7; transcribed from notebook output) | no |

Notes:

- `experiments/runs/` does not exist.
- No `config.json` exists anywhere under `experiments/`.
- `baselines/run_baseline.py` writes `dev_predictions.csv`, `scores/`, and one
  experiment-log row; it does not write `config.json`.
- The four DeBERTa attempts share one run name and one output directory. Later
  attempts overwrote earlier artifacts. `README.md` states that the artifacts
  were written to
  `MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/deberta_C_track1_seed42_lam1/`.
  They are not present in this repository.
- The four DeBERTa rows were appended to `experiments/experiment_log.csv`
  (rows 4-7) from the notebook's embedded experiment-log output. The values are
  the six-decimal values displayed there; the original full-precision CSV rows
  and run artifacts are on Drive and are not in the repository.
- `trial_data/baselines/*` contains organizer trial baselines (seed 2027) with
  797 Track 1 trial instances. These are not project runs and are excluded from
  this inventory.

## 2. Documentation inventory

| Topic | Where documented | Status |
| :--- | :--- | :--- |
| Data description | `final_data/README.md` (split sizes, file roles), `trial_data/README.md` (trial tracks), `evaluation_functions/README.md` (reference/prediction schema), `README.md` (Track 1 train/dev label counts and pair coverage) | partial |
| Baseline method and results | `README.md` ("Reproducing the baseline"), `baselines/run_baseline.py`, `experiments/experiment_log.csv`, baseline `scores/scores.json` and `scores/scores.txt` | complete |
| Main system method (C) | `README.md` ("Project overview", "Track 1 DeBERTa results"), `models/train_deberta.py`, `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | complete |
| Hyperparameters | `README.md` (5-epoch run), notebook config output (5-epoch configuration), `models/train_deberta.py` defaults (`--lr 2e-5`, `--epochs 3`, `--batch_size 16`, `--max_length 128`, `--warmup 0.1`, `--wd 1e-5`) | partial |
| Environment and install | `README.md` ("Environment setup"), `requirements.txt`, `requirements-colab.txt` | partial |
| Colab reproduction | `README.md` ("Google Colab notebook", "Manual Colab CLI"), `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | complete |
| Lambda selection | `README.md` and notebook record `lam=1.0`; the notebook recommends trying `{0.1, 0.5, 1.0, 2.0}` but records no sweep | missing |
| Ablations A and B | `README.md` defines methods A/B and gives commands; no A/B run folders, log rows, or scores exist | missing |
| Error analysis | `README.md` conclusions and per-label table for the best checkpoint; `docs/images/DiCoNLI_DeBERTa_Colab/confusion_matrix.png`; no separate systematic error analysis | partial |
| Limitations and selection bias | `README.md` notes dev was used for model selection; no dedicated limitations section | partial |
| AI tool use declaration | `README.md` ("AI tool use declaration") | complete |
| Individual contributions | `README.md` ("Individual contributions") contains `TODO` | missing |

## 3. Gaps list

| Gap | Fix belongs in |
| :--- | :--- |
| `analysis/` did not exist at audit start; it now contains this audit, `analysis/research_log.md`, and `analysis/paper_draft_notes.md`. | Resolved in this pass. |
| DeBERTa run artifacts are absent from the repository. All four attempts share `deberta_C_track1_seed42_lam1`, and later attempts overwrote earlier outputs. | `analysis/research_log.md`; user must provide Drive artifacts or accept lost/incomplete status |
| `experiments/experiment_log.csv` now includes the four DeBERTa rows appended from notebook output, but the original full-precision rows and run artifacts remain on Drive. | `analysis/documentation_audit.md`; user must provide Drive artifacts |
| Lambda selection is not documented. Only `lam=1.0` is recorded for method C. | `analysis/paper_draft_notes.md` |
| Ablations A and B were not run or recorded. | `README.md`, results, or `analysis/paper_draft_notes.md` |
| Individual contributions are still `TODO`. | `README.md` (requires names and roles) |
| Naming is inconsistent: the notebook uses `deberta_C_track1_seed42_lam1`, the CLI uses `deberta_C_mdeberta-v3-base_track1_seed42_lam1`, and the requested convention is `<method>_<model-short>_...`. | `README.md` ("Naming convention"); existing folders must not be renamed |
| `README.md` links to `docs/images/training_curves.png` and `docs/images/confusion_matrix.png`, but the files are under `docs/images/DiCoNLI_DeBERTa_Colab/`. | `README.md` |
| `README.md` records `torch 2.14.1+cu130` for the notebook run, while the local install instructions pin `torch==2.4.1`. | `README.md` (clarify local vs Colab environments) |
| `final_data/README.md` recommends `participant_labeled.csv` for training, but `models/train_deberta.py` calls `load_csv(..., require_reverse=True)` and therefore needs `reverse_pair_id`, which is present in `*_reference.csv`, not in `participant_labeled.csv`. | `README.md` (do not edit the read-only `final_data/` folder) |
| Dev is used for checkpoint selection and model comparison; dev scores are not unbiased. Test files and gold labels are not in `final_data/`. | `analysis/paper_draft_notes.md` |
| Error analysis is limited to one checkpoint, one per-label table, and one confusion matrix. | `analysis/paper_draft_notes.md` |
| The AI tool use declaration is generic and does not list tools or usage scope. | `README.md` (optional) |

## 4. Sources consulted

- `README.md`
- `final_data/README.md`
- `trial_data/README.md`
- `evaluation_functions/README.md`
- `starter_kit/README.md`
- `experiments/experiment_log.csv`
- `experiments/baselines/majority_seed42/` and
  `experiments/baselines/tfidf_pair_lr_seed42/`
- `models/train_deberta.py`, `baselines/run_baseline.py`,
  `common/data.py`, `common/logging_utils.py`
- `notebooks/DiCoNLI_DeBERTa_Colab.ipynb`
- `docs/images/DiCoNLI_DeBERTa_Colab/`
