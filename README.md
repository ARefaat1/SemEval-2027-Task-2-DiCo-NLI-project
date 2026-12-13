# SemEval-2027 Task 2: DiCo-NLI — Track 1

## Project overview

This repository is a Track 1 (English) SemEval-2027 Task 2 (DiCo-NLI) system
with baselines, controlled ablations, a $\mathbb{Z}_2$-equivariant NLI cross-encoder,
5-fold `StratifiedGroupKFold` CV, OOF-calibrated ensembling, and error analysis:

- `baselines/run_baseline.py`: CPU-only majority and TF-IDF pair baselines.
- `models/train_lexical_gbdt.py`: 5-fold directionally-symmetric TF-IDF + structural features + XGBoost model.
- `models/train_deberta.py`: Original DeBERTa fine-tuning with methods **A**, **B**, and **C**.
- `models/equivariant_nli.py`: $\mathbb{Z}_2$-equivariant dual-direction cross-encoder (`EquivariantDiCoCrossEncoder`) with pretrained 3-class NLI head fusion, product-of-entailment decomposition, and multi-sample dropout.
- `models/train_diconli.py`: Improved ablation & 5-fold `StratifiedGroupKFold` CV trainer (LLRD, auxiliary directional binary entailment loss, `NEGATIVE_OTHER` reverse augmentation, Jensen-Shannon consistency, R-Drop, label smoothing, logit export).
- `models/ensemble.py`: Directionally-symmetric multi-model blending with OOF-only temperature/weight calibration and symmetric class offsets (`b_FWD == b_BWD`).
- `models/error_analysis.py`: Quantitative and qualitative per-label/confusion error analysis generator.
- `notebooks/DiCoNLI_Improved_Colab.ipynb`: Executed Kaggle/Colab notebook running 5-fold CV across diverse NLI models, OOF-calibrated ensembling, confusion matrix plotting, and error analysis.
- `notebooks/DiCoNLI_DeBERTa_Colab.ipynb`: Earlier Colab prototyping notebook for method A/B/C.

The official scorer in `evaluation_functions/`, the data in `final_data/` and
`trial_data/`, and the starter kit in `starter_kit/` are read-only inputs.

> **Important data note:** Always use `final_data/train/dico_nli_train_track1_reference.csv` and `final_data/dev/dico_nli_dev_track1_reference.csv` (not the `.zip` archives). Only `*_reference.csv` includes `reverse_pair_id` needed by the official scorer and pair grouping; `reverse_pair_id`, `pair_id`, and `instance_id` are never used as model features.

## Environment setup (local, PowerShell)

Create and activate a virtual environment, then install the pinned packages:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install PyTorch separately with the build that matches your machine. For a
CUDA 12.1 machine:

```powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only DeBERTa smoke tests, use the default PyPI CPU wheel instead:

```powershell
python -m pip install torch==2.4.1
```

`mDeBERTa-v3` also needs `sentencepiece`:

```powershell
python -m pip install sentencepiece==0.2.0
```

## Reproducing the baseline (local)

Run from the repository root:

```powershell
python -m baselines.run_baseline --seed 42
```

This writes:

- `experiments/baselines/majority_seed42/dev_predictions.csv` + `scores/`
- `experiments/baselines/tfidf_pair_lr_seed42/dev_predictions.csv` + `scores/`

Expected Track 1 dev results (seed 42):

| System | Weighted F1 | SoftCons | HardCons | Macro F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority` | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| `tfidf_pair_lr` | 0.5495 | 0.8339 | 0.5776 | 0.5260 | 0.5545 |

## Track 1 DeBERTa results (method C, seed 42)

Latest successful notebook run: `deberta_C_track1_seed42_lam1` on an NVIDIA Tesla
T4 (`torch 2.14.1+cu130`, fp32). It fine-tuned `microsoft/mdeberta-v3-base`
(278,812,420 parameters) with method **C** (both directions per reciprocal pair
plus the consistency term), `lam=1.0`, `seed=42`, 5 epochs, `lr=2e-5`,
`batch_size=16`, `max_length=128`, `warmup_ratio=0.1`, and
`early_stopping_patience=5`.

The training set had 3,042 rows (881 FORWARD_ENTAILMENT, 881
BACKWARD_ENTAILMENT, 802 EQUIVALENCE, 478 NEGATIVE_OTHER) and the dev set had
660 rows (190 / 190 / 174 / 106). Reverse-pair coverage was 2,564 training rows
(1,282 reciprocal pairs) and 554 dev rows (277 reversible pairs), producing
1,760 training groups, 110 training batches, and 21 dev batches.

### Run summary (best checkpoint)

The notebook selects the checkpoint by dev HardCons. The best epoch was epoch 3.

| Metric | Value |
| :--- | ---: |
| Best epoch | 3 |
| Weighted F1 | 0.7678 |
| Macro F1 | 0.7364 |
| Accuracy | 0.7773 |
| SoftCons | 0.8845 |
| HardCons | 0.8231 |
| Dev loss | 0.6447 |

### Per-epoch history

| Epoch | Train loss | Dev loss | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.3283 | 1.0967 | 0.5483 | 0.4900 | 0.6030 | 0.7184 | 0.5921 |
| 2 | 0.8998 | 0.7169 | 0.7154 | 0.6774 | 0.7273 | 0.8989 | 0.7834 |
| 3 | 0.5762 | 0.6447 | 0.7678 | 0.7364 | 0.7773 | 0.8845 | 0.8231 |
| 4 | 0.4451 | 0.6127 | 0.7869 | 0.7626 | 0.7864 | 0.8736 | 0.8051 |
| 5 | 0.3608 | 0.6045 | 0.8010 | 0.7765 | 0.8015 | 0.8736 | 0.8195 |

### Per-label metrics (best checkpoint, epoch 3)

| Label | Support | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| EQUIVALENCE | 174 | 0.7733 | 0.7644 | 0.7688 |
| FORWARD_ENTAILMENT | 190 | 0.8301 | 0.9000 | 0.8636 |
| BACKWARD_ENTAILMENT | 190 | 0.7905 | 0.8737 | 0.8300 |
| NEGATIVE_OTHER | 106 | 0.5972 | 0.4057 | 0.4831 |

### Consistency diagnostics (best checkpoint)

| Quantity | Count | Rate |
| :--- | ---: | ---: |
| Reversible dev pairs | 277 | — |
| Soft-consistent pairs | 245 | 0.8845 |
| Hard-correct pairs | 228 | 0.8231 |

![Training and validation curves](docs/images/DiCoNLI_DeBERTa_Colab/training_curves.png)

![Dev confusion matrix (best checkpoint)](docs/images/DiCoNLI_DeBERTa_Colab/confusion_matrix.png)

### Comparison with baselines

| System | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority` | 0.1287 | 0.1118 | 0.2879 | 0.0000 | 0.0000 |
| `tfidf_pair_lr` | 0.5495 | 0.5260 | 0.5545 | 0.8339 | 0.5776 |
| DeBERTa method C (epoch 3) | 0.7678 | 0.7364 | 0.7773 | 0.8845 | 0.8231 |

### DeBERTa entries in the notebook experiment log

The notebook's final cell displayed these `deberta_C_track1_seed42_lam1` runs
(method C, `lam=1.0`, seed 42, batch size 16, max length 128):

| Timestamp (UTC) | Learning rate | Epochs | Weighted F1 | Macro F1 | Accuracy | SoftCons | HardCons |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-12-10T16:49:57 | 2e-5 | 3 | 0.7452 | 0.7051 | 0.7591 | 0.8917 | 0.8195 |
| 2026-12-10T17:14:16 | 2e-5 | 5 | 0.7678 | 0.7364 | 0.7773 | 0.8845 | 0.8231 |
| 2026-12-10T17:29:35 | 1e-5 | 30 | 0.7971 | 0.7697 | 0.8030 | 0.9134 | 0.8484 |
| 2026-12-10T17:41:27 | 2e-5 | 5 | 0.7678 | 0.7364 | 0.7773 | 0.8845 | 0.8231 |

### Conclusions

- Method C clearly beats both CPU baselines on dev: +0.218 Weighted F1 over
  `tfidf_pair_lr` and +0.639 over `majority`.
- Loss decreases monotonically. Dev HardCons peaks at epoch 3 (0.8231), so the
  notebook saves that checkpoint, even though Weighted F1, Macro F1, and
  accuracy keep improving through epoch 5 (0.8010 / 0.7765 / 0.8015). HardCons
  and F1 therefore trade off, and the HardCons-selected checkpoint is not the
  best-F1 checkpoint.
- Forward and backward entailment are strong (F1 0.8636 and 0.8300). The main
  weakness is `NEGATIVE_OTHER` (F1 0.4831, recall 0.4057); most of its errors go
  to `EQUIVALENCE`, `FORWARD_ENTAILMENT`, and `BACKWARD_ENTAILMENT`.
- Reciprocal consistency is high but not perfect on dev: 245/277 pairs are
  soft-consistent and 228/277 are hard-correct.
- The experiment log shows that a lower learning rate with longer training helps:
  the 30-epoch, `lr=1e-5` entry reached Weighted F1 0.7971, Macro F1 0.7697,
  accuracy 0.8030, SoftCons 0.9134, and HardCons 0.8484 (see the table above),
  all better than the executed 5-epoch run.

Artifacts for this run were written to
`MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/deberta_C_track1_seed42_lam1/`
(`history.csv`, `dev_predictions.csv`, `scores/`, `best_model.pt`,
`notebook_config.json`, `run_summary.md`, `training_curves.png`,
`confusion_matrix.png`).

## Improved System: Equivariant Dual-Direction Cross-Encoder & Ensemble

### Controlled Ablations (Track 1 Dev, 660 rows, seed 42)

Starting from the prior `mdeberta-v3-base` Method C baseline (`0.7773` acc / `0.7678` Weighted F1 / `0.8231` HardCons at 5 epochs, or `0.8030` acc / `0.7971` Weighted F1 at 30 epochs), controlled ablations on an NVIDIA RTX 3060 (`bf16`, `max_length=64`) show the contribution of each improvement:

| Run / Variant | Backbone / Method | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `majority` | Majority class | 0.2879 | 0.1287 | 0.1118 | 0.0000 | 0.0000 |
| `tfidf_pair_lr` | Char TF-IDF + LR | 0.5545 | 0.5495 | 0.5260 | 0.8339 | 0.5776 |
| `lexical_sym_cv5_seed42` | 5-fold symmetric TF-IDF + lexical + XGB | 0.6742 | 0.6750 | 0.6516 | 0.8231 | 0.6823 |
| Prior DeBERTa C (5 ep) | `microsoft/mdeberta-v3-base` | 0.7773 | 0.7678 | 0.7364 | 0.8845 | 0.8231 |
| `abl_v1_std_deberta_v3_base_mse` | `microsoft/deberta-v3-base` (std, MSE) | 0.8258 | 0.8225 | 0.8029 | 0.9061 | 0.8412 |
| `abl_v2_std_deberta_v3_base_js_negaug_sym` | + JS loss + `NEGATIVE_OTHER` rev aug + sym eval | 0.8348 | 0.8358 | 0.8146 | 0.9170 | 0.8628 |
| `abl_v3_eq_deberta_v3_base` | `EquivariantDiCoCrossEncoder` + aux entail + LLRD | 0.8364 | 0.8371 | 0.8204 | 0.9314 | 0.8592 |
| `abl_v4_eq_deberta_v3_base_nli` | + NLI-pretrained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | 0.8576 | 0.8552 | 0.8359 | **0.9603** | 0.9025 |

### 5-Fold `StratifiedGroupKFold` CV & OOF-Calibrated Ensembles (Local RTX 3060)

All 5-fold CV runs group by `pair_id` so reciprocal pairs never split across folds and checkpoints are selected strictly on in-fold validation (zero dev selection bias):

| Run | Backbone / Blend | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `cv5_eq_deberta_v3_base_nli` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (raw) | 0.8515 | 0.8556 | 0.8331 | 0.9061 | 0.8773 |
| `cal_cv5_deberta_nli` | Same 5-fold model + OOF-only calibration | 0.8621 | 0.8608 | 0.8383 | 0.9422 | 0.9061 |
| `cv5_eq_tasksource_nli` | `sileod/deberta-v3-base-tasksource-nli` | 0.8364 | 0.8365 | 0.8175 | 0.9386 | 0.8700 |
| `cv5_eq_roberta_base_nli` | `cross-encoder/nli-roberta-base` | 0.8182 | 0.8191 | 0.7972 | 0.9206 | 0.8520 |
| `cv5_eq_modernbert_base` | `answerdotai/ModernBERT-base` | 0.7818 | 0.7821 | 0.7562 | 0.9170 | 0.8267 |
| **`ens_cv5_slsqp_check`** | OOF-calibrated SLSQP blend (`DeBERTa-NLI + RoBERTa-NLI + ModernBERT`) | **0.8667** | **0.8639** | **0.8435** | **0.9603** | **0.9134** |
| `ens_cv5_diverse_oof_cal` | OOF-calibrated blend adding `tasksource-nli` | 0.8515 | 0.8467 | 0.8238 | 0.9603 | 0.9061 |

### Executed Kaggle Notebook Run (`notebooks/DiCoNLI_Improved_Colab.ipynb`, Tesla T4, `fp32`)

Running `notebooks/DiCoNLI_Improved_Colab.ipynb` end-to-end on a Kaggle Tesla T4 (`fp32`, `N_FOLDS=5`, `seed=42`) reproduced the 5-fold diverse ensemble pipeline:

| Kaggle Run | Backbone / Blend | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `kaggle_nb_cv5_deberta_nli` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | 0.8500 | 0.8536 | 0.8314 | 0.9097 | 0.8773 |
| `kaggle_nb_cv5_tasksource_nli` | `sileod/deberta-v3-base-tasksource-nli` | 0.8258 | 0.8273 | 0.8077 | 0.9242 | 0.8556 |
| `kaggle_nb_cv5_roberta_nli` | `cross-encoder/nli-roberta-base` | 0.8182 | 0.8192 | 0.7974 | 0.9206 | 0.8520 |
| **`kaggle_nb_ens_oof_cal`** | OOF-calibrated ensemble of the 3 CV models above | **0.8485** | **0.8436** | **0.8217** | **0.9639** | **0.9025** |

![Improved Kaggle ensemble dev confusion matrix](docs/images/DiCoNLI_Improved_Colab/confusion_matrix.png)

### Reproducing the Improved Pipeline (CLI)

Run unit tests (no model download required):

```powershell
python -m pytest tests/
```

Reproduce the symmetric lexical + XGBoost model and 5-fold CV neural models:

```powershell
python -m models.train_lexical_gbdt --seed 42 --n_folds 5 --out_dir experiments/lexical_sym_cv5_seed42

python -m models.train_diconli --arch equivariant --method EQ --model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli --n_folds 5 --aux_entail_weight 0.5 --rdrop_weight 0.25 --llrd 0.95 --head_lr_mult 3.0 --label_smoothing 0.05 --neg_weight 1.25 --epochs 5 --batch_size 16 --max_length 64 --lr 1.5e-5 --precision bf16 --save_logits --out_dir experiments/cv5_eq_deberta_v3_base_nli

python -m models.train_diconli --arch equivariant --method EQ --model cross-encoder/nli-roberta-base --n_folds 5 --aux_entail_weight 0.5 --rdrop_weight 0.2 --llrd 0.95 --head_lr_mult 3.0 --label_smoothing 0.05 --neg_weight 1.0 --epochs 6 --batch_size 16 --max_length 64 --lr 2e-5 --precision bf16 --save_logits --out_dir experiments/cv5_eq_roberta_base_nli

python -m models.train_diconli --arch equivariant --method EQ --model answerdotai/ModernBERT-base --n_folds 5 --aux_entail_weight 0.5 --rdrop_weight 0.2 --llrd 0.95 --head_lr_mult 3.0 --label_smoothing 0.05 --neg_weight 1.0 --epochs 6 --batch_size 16 --max_length 64 --lr 3e-5 --precision bf16 --save_logits --out_dir experiments/cv5_eq_modernbert_base

python -m models.ensemble --run_dirs experiments/cv5_eq_deberta_v3_base_nli experiments/cv5_eq_roberta_base_nli experiments/cv5_eq_modernbert_base experiments/lexical_sym_cv5_seed42 --calibrate_oof --mode probs --out_dir experiments/ens_cv5_slsqp_check

python -m models.error_analysis --predictions experiments/ens_cv5_slsqp_check/dev_predictions.csv --out experiments/ens_cv5_slsqp_check/error_analysis.md
```

*(Use `--precision fp32` on T4 GPUs or CPU. Full error analysis reports are stored in `experiments/ens_cv5_slsqp_check/error_analysis.md` and `experiments/abl_v4_eq_deberta_v3_base_nli/error_analysis.md`.)*

## Google Colab notebook (recommended for prototyping)

Open `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` in Google Colab. It mounts Drive,
clones (or pulls) the GitHub repository into `/content`, installs the Colab-only
dependencies, trains method A, B, or C on Track 1, and writes per-epoch history,
training curves, a confusion matrix, per-label metrics, consistency diagnostics,
and official scores. The `experiments/` directory in the clone is symlinked to
Drive, so every run artifact persists after the runtime disconnects.

1. Set the runtime to a T4 GPU.
2. Add a Colab secret named `GITHUB_TOKEN` with read access to
   `ARefaat1/SemEval-2027-Task-2-DiCo-NLI-project`; the setup cell reads it with
   `google.colab.userdata`.
3. Run the cells top to bottom. The setup cell clones the `main` branch into
   `/content/SemEval-2027-Task-2-DiCo-NLI-project` and saves outputs to
   `MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments`.
4. Edit only the Configuration cell to change method, lambda, seed, learning
   rate, batch size, epochs, or sequence length. The defaults are method C,
   `lam=1.0`, `seed=42`, 5 epochs, `lr=2e-5`, and `batch_size=16`.

The notebook does not execute automatically. It intentionally keeps fp32 and
uses dev only for model selection. For a quick smoke test, switch the data paths
in the Configuration cell to `trial_data/dico_nli_trial_track1_hidden_gold.csv`.
If the `sentencepiece` wheel fails to build during the requirements install, run
the extra `!pip install -q -U protobuf sentencepiece` cell before the import
cells, as in the executed notebook.

Run outputs go to
`MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/deberta_<method>_track1_seed<seed>[_lam<lam>]/`:

| File | Content |
| :--- | :--- |
| `history.csv` | Per-epoch train loss, dev loss, and dev metrics |
| `dev_predictions.csv` | Official `instance_id,label` dev predictions |
| `scores/scores.json` | Full official scorer report |
| `scores/scores.txt` | Compact official score output |
| `best_model.pt` | Best dev-HardCons checkpoint |
| `notebook_config.json` | Exact configuration used for the run |
| `run_summary.md` | Human-readable result summary |
| `training_curves.png` | Loss and metric plots |
| `confusion_matrix.png` | Dev confusion matrix |

## Manual Colab CLI (alternative)

The notebook above is the recommended path. These commands are the headless
alternative. Use a Colab runtime with a T4 GPU and paste these cells one by one.

### Cell 1: mount Drive, clone the repository, and persist outputs

```python
from google.colab import drive
drive.mount('/content/drive')
import os, shutil, subprocess

REPO = '/content/SemEval-2027-Task-2-DiCo-NLI-project'
DRIVE_EXP = '/content/drive/MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments'
if not os.path.isdir(os.path.join(REPO, '.git')):
    subprocess.run([
        'git', 'clone', '--branch', 'main',
        'https://github.com/ARefaat1/SemEval-2027-Task-2-DiCo-NLI-project.git', REPO,
    ], check=True)

os.makedirs(DRIVE_EXP, exist_ok=True)
experiments = os.path.join(REPO, 'experiments')
if not os.path.islink(experiments):
    if os.path.exists(experiments):
        shutil.rmtree(experiments)
    os.symlink(DRIVE_EXP, experiments)

%cd /content/SemEval-2027-Task-2-DiCo-NLI-project
assert os.path.isdir('evaluation_functions'), 'evaluation_functions/ not found'
assert os.path.isdir('final_data'), 'final_data/ not found'
```

If the repository is private, clone with a token URL (for example
`https://x-access-token:$GITHUB_TOKEN@github.com/...`) and restore the token-free
`origin` URL afterwards, as the notebook setup cell does.

### Cell 2: check the GPU

```python
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
```

### Cell 3: install dependencies (do not reinstall torch)

```python
!pip install -q -r requirements-colab.txt
# If the pinned sentencepiece wheel fails to build, run this fallback:
!pip install -q -U protobuf sentencepiece
```

### Cell 4: run methods A, B, and C for seed 42

```python
!python -m models.train_deberta --method A --seed 42 --train final_data/train/dico_nli_train_track1_reference.csv --dev final_data/dev/dico_nli_dev_track1_reference.csv --out_dir experiments/deberta_A_track1_seed42
!python -m models.train_deberta --method B --seed 42 --train final_data/train/dico_nli_train_track1_reference.csv --dev final_data/dev/dico_nli_dev_track1_reference.csv --out_dir experiments/deberta_B_track1_seed42
!python -m models.train_deberta --method C --lam 1.0 --seed 42 --train final_data/train/dico_nli_train_track1_reference.csv --dev final_data/dev/dico_nli_dev_track1_reference.csv --out_dir experiments/deberta_C_lam1.0_track1_seed42
```

### Cell 5: loop over seeds 43 and 44 for A, B, and C

```python
import subprocess, sys

TRAIN = 'final_data/train/dico_nli_train_track1_reference.csv'
DEV = 'final_data/dev/dico_nli_dev_track1_reference.csv'

for seed in (43, 44):
    for method in ('A', 'B', 'C'):
        if method == 'C':
            out_dir = f'experiments/deberta_C_lam1.0_track1_seed{seed}'
        else:
            out_dir = f'experiments/deberta_{method}_track1_seed{seed}'
        command = [
            sys.executable, '-m', 'models.train_deberta',
            '--method', method,
            '--seed', str(seed),
            '--train', TRAIN,
            '--dev', DEV,
            '--out_dir', out_dir,
        ]
        if method == 'C':
            command += ['--lam', '1.0']
        print('Running:', ' '.join(command))
        subprocess.run(command, check=True)
```

### Cell 6: print the experiment log

```python
import pandas as pd
pd.set_option('display.max_columns', None)
display(pd.read_csv('experiments/experiment_log.csv'))
```

## Expected outputs and file locations

| Entry point | Output |
| :--- | :--- |
| `baselines/run_baseline.py` | `experiments/baselines/<system>_seed<seed>/dev_predictions.csv`, `scores/` |
| `models/train_deberta.py` | `--out_dir/config.json`, `dev_predictions.csv`, `scores/` |
| `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | `MyDrive/SemEval-2027-Task-2-DiCo-NLI/experiments/deberta_<method>_track1_seed<seed>[_lam<lam>]/` with `history.csv`, `dev_predictions.csv`, `scores/`, plots, `best_model.pt`, `notebook_config.json`, `run_summary.md` |
| `--save_model` | `--out_dir/model.pt` (best dev HardCons epoch) |
| Both scripts and the notebook | one row appended to `experiments/experiment_log.csv` (the Drive copy when using the notebook) |

`dev_predictions.csv` always has exactly `instance_id,label`, with no duplicate
ids.

## Individual contributions

| Name | Contribution |
| :--- | :--- |
| TODO | TODO |

## AI tool use declaration

The baseline code, tests, and documentation in this repository were written with
the help of AI coding assistants (`opencode` and Gemini/Antigravity). Specifically,
AI assistance was used for implementing the $\mathbb{Z}_2$-equivariant architecture,
5-fold CV training/calibration scripts, Kaggle/Colab notebook automation, unit tests,
and documentation. The team is responsible for reviewing all code and verifying
all reported experimental results.
