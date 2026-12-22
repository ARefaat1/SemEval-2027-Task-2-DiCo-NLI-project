# SemEval-2027 Task 2 (DiCo-NLI) — Track 1 Final Project Report

**Report date:** 2026-12-22  
**Task / track:** Track 1 — English monolingual  
**Repository status:** branch `develop`, latest experiment commit `d8de7cb` (`best experiment added`)  
**Final selected system:** `ens_cv5_slsqp_check`  
**Final verification directory:** `results/check/`

---

## 1. Executive Summary

This project builds a Track 1 system for SemEval-2027 Task 2 (DiCo-NLI): given a
pair of short English phrases `(text1, text2)`, predict one of four labels:

- `EQUIVALENCE`: each phrase entails the other.
- `FORWARD_ENTAILMENT`: `text1` entails `text2`, but not vice versa.
- `BACKWARD_ENTAILMENT`: `text2` entails `text1`, but not vice versa.
- `NEGATIVE_OTHER`: neither direction entails the other.

Swapping the two phrases applies a deterministic label involution:
`EQUIVALENCE -> EQUIVALENCE`, `FORWARD_ENTAILMENT <-> BACKWARD_ENTAILMENT`,
`NEGATIVE_OTHER -> NEGATIVE_OTHER`. The official task additionally scores
directional consistency over reciprocal pairs (`SoftCons`, `HardCons`).

The core contribution is a **$\mathbb{Z}_2$-equivariant dual-direction
cross-encoder** that enforces swap symmetry by construction, combined with
NLI-pretrained head fusion, product-of-entailment decomposition, 5-fold
`StratifiedGroupKFold` CV grouped by `pair_id`, OOF-only calibration, and a
multi-architecture SLSQP ensemble.

### Final result (`ens_cv5_slsqp_check`, official Track 1 dev)

| Metric | Value |
| :--- | ---: |
| Accuracy | **0.8667** (572 / 660) |
| Weighted F1 | **0.8639** |
| Macro F1 | **0.8435** |
| SoftCons | **0.9603** (266 / 277 pairs) |
| HardCons | **0.9134** (253 / 277 pairs) |

- Final predictions: `dev_predictions.csv` (repo root), byte-identical to
  `experiments/ens_cv5_slsqp_check/dev_predictions.csv`.
- Official score report: `results/check/scores.json` and
  `results/check/scores.txt` (`weighted_f1: 0.863936163838`,
  `soft_cons: 0.960288808664`, `hard_cons: 0.913357400722`).
- Compared with the strongest CPU baseline (`tfidf_pair_lr`): **+0.3144
  Weighted F1**, **+0.3121 Accuracy**, **+0.1264 SoftCons**, **+0.3357 HardCons**.
- Compared with the original `mdeberta-v3-base` method C run: **+0.0961 Weighted
  F1**, **+0.0894 Accuracy**, **+0.0758 SoftCons**, **+0.0903 HardCons**.

The unit test suite passes: **21 passed** in 22.22s
(`.\starter_kit\dicoNLI\Scripts\python.exe -m pytest tests/ -q`).

---

## 2. Data and Evaluation Protocol

### 2.1 Data files

The system uses the official final Track 1 reference CSVs:

```text
final_data/train/dico_nli_train_track1_reference.csv
final_data/dev/dico_nli_dev_track1_reference.csv
```

Only `*_reference.csv` includes `reverse_pair_id`, which is required for
reciprocal pair grouping and the official consistency metrics. Reference columns:

```text
instance_id,pair_id,text1_lang,text2_lang,text1,text2,reverse_pair_id,label
```

`instance_id`, `pair_id`, and `reverse_pair_id` are **never** used as model
features. Only `text1`, `text2`, and `label` are modelling inputs.

| Split | Rows | Groups / pairs | `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | `EQUIVALENCE` | `NEGATIVE_OTHER` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| Train | 3,042 | 1,760 training groups; 2,564 rows (1,282) in reciprocal pairs | 881 | 881 | 802 | 478 |
| Dev | 660 | 277 reversible pairs (554 rows) | 190 | 190 | 174 | 106 |

The trial bundle in `trial_data/` is not used for training or final evaluation;
it is reserved for optional smoke tests of the starter kit. Its own naive
baselines are summarized in `trial_data/baselines/baseline_summary.json`
(majority Weighted F1 `0.1498`, random Weighted F1 `0.2257–0.2696`).

### 2.2 Official metrics (`evaluation_functions/`)

- `weighted_f1`: weighted F1 across all four labels (headline classification metric).
- `soft_cons`: prediction-level directional compatibility over reciprocal pairs.
- `hard_cons`: strict paired correctness over reciprocal pairs.
- Diagnostics: macro F1, accuracy, per-label precision/recall/F1, confusion
  matrix, reversible-pair counts, and bounded pair-level error lists.

### 2.3 Leakage prevention

- 5-fold `StratifiedGroupKFold` groups by `pair_id`, so `(A, B)` and `(B, A)`
  never split across train/validation folds.
- Fold checkpoints are selected strictly on in-fold validation using
  `0.5 * weighted_f1 + 0.5 * hard_cons`; dev is never used for checkpoint
  selection in 5-fold runs.
- Ensemble temperatures, simplex weights, and symmetric class offsets are fitted
  only on out-of-fold (OOF) training logits.
- Dev labels are used only for final reporting/comparison of candidate runs.

---

## 3. Method

### 3.1 $\mathbb{Z}_2$-Equivariant Dual-Direction Cross-Encoder

Implemented in `models/equivariant_nli.py` and trained by
`models/train_diconli.py`.

Given pooled representations `h_ab` for `(A, B)` and `h_ba` for `(B, A)`:

- **Symmetric branch** consumes
  `[0.5*(h_ab + h_ba), |h_ab - h_ba|, h_ab * h_ba]` (plus the same combinations
  of pretrained 3-class NLI logits when available) and predicts
  `[z_eq, z_neg, z_ent_base]`.
- **Antisymmetric branch** uses bias-free linear layers and odd `tanh` activation
  on `h_ab - h_ba` (plus `nli_ab - nli_ba`) to produce `dir_score`, setting
  `z_fwd = z_ent_base + dir_score`, `z_bwd = z_ent_base - dir_score`.
- **Product-of-entailment decomposition** adds
  `decomp_scale * [log P(ab)+log P(ba), log P(ab)+log(1-P(ba)), log(1-P(ab))+log P(ba), log(1-P(ab))+log(1-P(ba))]`
  from a shared binary entailment head.
- By construction, swapping the input order permutes the logits exactly up to
  floating-point precision: `logits(B, A) == logits(A, B)[:, REV_PERM]`.
- Pretrained 3-class NLI logits (`entailment`, `neutral`, `contradiction`) are
  detected by label name and fused equivariantly into the head.
- Multi-sample dropout (`5` samples) stabilizes the new head.

### 3.2 Training recipe

- Backbones: NLI-pretrained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`,
  `cross-encoder/nli-roberta-base`, `answerdotai/ModernBERT-base`; also explored
  `sileod/deberta-v3-base-tasksource-nli`, `microsoft/deberta-v3-base`, and
  `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`.
- Loss: weighted cross-entropy with label smoothing `0.05`, auxiliary binary
  directional entailment BCE (`aux_entail_weight=0.5`), R-Drop consistency
  (`rdrop_weight=0.2–0.25` in 5-fold runs), and optional symmetric JS consistency.
- Optimization: Layer-wise Learning Rate Decay (`llrd=0.95`), `3x` head LR,
  cosine scheduling with `0.1` warmup, gradient clipping `1.0`, batch size 16
  (8 with grad accumulation 2 for large models), `max_length=64`, mostly `bf16`
  on an RTX 3060 and `fp32` on Kaggle T4.
- Unique-pair batching collapses reciprocal pairs into one dual-direction example
  with weight `2.0`; `NEGATIVE_OTHER` uses `neg_weight=1.0–1.25`.

### 3.3 Symmetric Lexical + XGBoost model

Implemented in `models/train_lexical_gbdt.py`. It uses:

- Character n-gram (`2..5`) and word n-gram (`1..2`) TF-IDF representations of
  `t1`, `t2`, `t1-t2`, and `|t1-t2|` with logistic regression and
  `NEGATIVE_OTHER` reverse augmentation.
- 23 directional and structural features (token/character length ratios, Jaccard
  overlap, asymmetric inclusion coverage, substring/subsequence containment,
  prefix/suffix match, numeric comparisons, preposition mismatches) fed to
  `XGBClassifier`.
- Symmetric test-time averaging:
  `0.5 * (log_p(A, B) + log_p(B, A)[:, REV_PERM])`.
- 5-fold grouped CV (`lexical_sym_cv5_seed42`).

### 3.4 OOF-only calibration and ensembling

Implemented in `models/ensemble.py`:

1. Fit per-model temperature `T_m` by minimizing OOF negative log-likelihood.
2. Solve a simplex-constrained SLSQP problem for non-negative weights summing to 1.
3. Grid-search directionally-symmetric class offsets `(b_eq, b_neg)` with
   `b_FWD == b_BWD == 0` to maximize `0.5 * WeightedF1 + 0.5 * HardCons` on OOF.
4. Apply `(w, T, b_eq, b_neg)` once to held-out dev (and optional test) logits.
5. Blend in either probability space (`probs`) or logit space (`logits`).

---

## 4. Experiment Results

All numbers are Track 1 dev (`660` rows) unless stated otherwise. Columns are
Accuracy / Weighted F1 / Macro F1 / SoftCons / HardCons.

### 4.1 Baselines

| Run | Method | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `majority_seed42` | Majority class | 0.2879 | 0.1287 | 0.1118 | 0.0000 | 0.0000 |
| `tfidf_pair_lr_seed42` | Char TF-IDF + LR | 0.5545 | 0.5495 | 0.5260 | 0.8339 | 0.5776 |
| `lexical_sym_cv5_seed42` | 5-fold symmetric TF-IDF + lexical + XGB | 0.6742 | 0.6750 | 0.6516 | 0.8231 | 0.6823 |

### 4.2 Original DeBERTa method A/B/C run (Colab T4, fp32)

`deberta_C_track1_seed42_lam1` fine-tuned `microsoft/mdeberta-v3-base` with
method C, `lam=1.0`, 5 epochs, `lr=2e-5`, `batch_size=16`, `max_length=128`.
Best epoch (selected by dev HardCons) was epoch 3:

| Metric | Value |
| :--- | ---: |
| Weighted F1 | 0.7678 |
| Macro F1 | 0.7364 |
| Accuracy | 0.7773 |
| SoftCons | 0.8845 |
| HardCons | 0.8231 |

Per-label at epoch 3: `EQUIVALENCE` F1 `0.7688`, `FORWARD_ENTAILMENT` `0.8636`,
`BACKWARD_ENTAILMENT` `0.8300`, `NEGATIVE_OTHER` `0.4831` (recall `0.4057`).
The notebook experiment log also records a 30-epoch `lr=1e-5` run at Weighted F1
`0.7971`, Macro F1 `0.7697`, Accuracy `0.8030`, SoftCons `0.9134`, HardCons `0.8484`.
Training and confusion-matrix figures are under
`docs/images/DiCoNLI_DeBERTa_Colab/`.

### 4.3 Controlled single-split ablations (RTX 3060, bf16)

All runs use `max_length=64`, `batch_size=16`, `lr=2e-5`, 6 epochs (unless
noted), seed 42.

| Run | Backbone / Method | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `abl_v1_std_deberta_v3_base_mse` | `microsoft/deberta-v3-base`, standard C, MSE consistency | 0.8258 | 0.8225 | 0.8029 | 0.9061 | 0.8412 |
| `abl_v2_std_deberta_v3_base_js_negaug_sym` | + JS loss + `NEGATIVE_OTHER` reverse augmentation + symmetric eval | 0.8348 | 0.8358 | 0.8146 | 0.9170 | 0.8628 |
| `abl_v3_eq_deberta_v3_base` | `EquivariantDiCoCrossEncoder` + aux entail + LLRD | 0.8364 | 0.8371 | 0.8204 | 0.9314 | 0.8592 |
| `abl_v4_eq_deberta_v3_base_nli` | + NLI-pretrained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | **0.8576** | **0.8552** | **0.8359** | **0.9603** | **0.9025** |
| `v5_eq_deberta_v3_large_nli` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, 5 ep, `lr=1.2e-5`, `batch_size=8` × grad accum 2 | 0.8348 | 0.8343 | 0.8181 | 0.9422 | 0.8628 |

Key ablation findings:

- Equivariant architecture + auxiliary directional loss improves over the standard
  method C baseline (`+0.015` Weighted F1, `+0.025` SoftCons, `+0.018` HardCons
  over v1).
- NLI-pretrained backbone fusion is the single largest gain (`v4` vs `v3`:
  `+0.021` Accuracy, `+0.018` Weighted F1, `+0.029` SoftCons, `+0.043` HardCons).
- The DeBERTa-v3-large backbone did **not** beat the base NLI model on the
  single split; best epoch was 3 (`dev_metrics`: Weighted F1 `0.8343`).
- `abl_v4` error analysis is in
  `experiments/abl_v4_eq_deberta_v3_base_nli/error_analysis.md`.

### 4.4 5-fold `StratifiedGroupKFold` CV neural models

All 5-fold runs use grouped folds by `pair_id`, in-fold composite checkpoint
selection, and export OOF and dev logits (`oof_logits.npz`, `dev_logits.npz`).

| Run | Backbone | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `cv5_eq_deberta_v3_base_nli` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (raw) | 0.8515 | 0.8556 | 0.8331 | 0.9061 | 0.8773 |
| `cv5_eq_tasksource_nli` | `sileod/deberta-v3-base-tasksource-nli` | 0.8364 | 0.8365 | 0.8175 | 0.9386 | 0.8700 |
| `cv5_eq_roberta_base_nli` | `cross-encoder/nli-roberta-base` | 0.8182 | 0.8191 | 0.7972 | 0.9206 | 0.8520 |
| `cv5_eq_modernbert_base` | `answerdotai/ModernBERT-base` | 0.7818 | 0.7821 | 0.7562 | 0.9170 | 0.8267 |
| `cal_cv5_deberta_nli` | Same 5-fold DeBERTa-NLI + OOF-only calibration | 0.8621 | 0.8608 | 0.8383 | 0.9422 | 0.9061 |

Best epochs / OOF diagnostics:

| Run | Config best epoch (aggregate) | OOF Weighted F1 | OOF Macro F1 | OOF Accuracy | OOF SoftCons | OOF HardCons |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cv5_eq_deberta_v3_base_nli` | 4 | 0.8377 | 0.8183 | 0.8350 | 0.9173 | 0.8565 |
| `cv5_eq_tasksource_nli` | 4 | 0.8401 | 0.8194 | 0.8399 | 0.9360 | 0.8744 |
| `cv5_eq_roberta_base_nli` | 4 | 0.8287 | 0.8083 | 0.8281 | 0.9290 | 0.8580 |
| `cv5_eq_modernbert_base` | 3 | 0.7675 | 0.7404 | 0.7692 | 0.9306 | 0.8198 |

Per-fold details for every CV model are stored in each run's `config.json`
(`fold_summaries`) and `history_fold1.csv`–`history_fold5.csv`.

### 4.5 Ensembles (OOF-calibrated and exploratory)

| Run | Blend | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ens_cv5_3arch` | OOF logit blend (`DeBERTa-NLI + RoBERTa-NLI + ModernBERT + lexical`) | 0.8576 | 0.8534 | 0.8320 | 0.9639 | 0.9097 |
| `ens_cv5_nli2_lex` | OOF prob blend (`DeBERTa-NLI + RoBERTa-NLI + lexical`) | 0.8591 | 0.8573 | 0.8376 | 0.9495 | 0.8989 |
| `ens_cv5_nli2_lex_lbfgs` | L-BFGS logit blend (`DeBERTa-NLI + RoBERTa-NLI + lexical`) | 0.8500 | 0.8457 | 0.8243 | 0.9567 | 0.8989 |
| `ens_prelim_check` | Fixed-weight prob blend (single-split `abl_v4 + v5_large + abl_v3 + lexical`) | 0.8652 | 0.8639 | 0.8451 | 0.9495 | 0.9025 |
| `ens_cv5_diverse_oof_cal` | OOF prob blend (`DeBERTa + tasksource + RoBERTa + ModernBERT + lexical`) | 0.8515 | 0.8467 | 0.8238 | 0.9603 | 0.9061 |
| **`ens_cv5_slsqp_check`** | **OOF SLSQP prob blend (`DeBERTa-NLI + RoBERTa-NLI + ModernBERT`; lexical weight ~0)** | **0.8667** | **0.8639** | **0.8435** | **0.9603** | **0.9134** |

Calibration parameters:

- **`ens_cv5_slsqp_check`** (`mode=probs`): weights
  `[0.4702, 0.3536, 0.1762, ~0.0]`, temperatures
  `[1.3876, 1.4101, 1.1529, 1.2522]`, `b_eq=+0.30`, `b_neg=-0.50`.
- **`ens_cv5_3arch`** (`mode=logits`): weights
  `[0.3122, 0.2629, 0.2711, 0.1538]`, temperatures
  `[0.9616, 0.9977, 0.9168, 0.9330]`, `b_eq=+0.30`, `b_neg=-1.10`.
- **`ens_cv5_nli2_lex`** (`mode=probs`): weights
  `[0.4805, 0.4148, 0.1047]`, temperatures
  `[1.0967, 1.0298, 0.6520]`, `b_eq=-0.10`, `b_neg=-0.60`.
- **`ens_cv5_nli2_lex_lbfgs`** (`mode=logits`): weights
  `[0.3603, 0.3318, 0.3079]`, temperatures
  `[0.9468, 1.0244, 1.1008]`, `b_eq=-0.50`, `b_neg=-1.30`.
- **`ens_cv5_diverse_oof_cal`** (`mode=probs`): tasksource-nli received the
  largest weight (`0.5166`), followed by RoBERTa (`0.2384`), DeBERTa (`0.1347`),
  ModernBERT (`0.1102`), lexical (`~0.0`); `b_eq=-0.20`, `b_neg=-0.70`.
- **`ens_prelim_check`** uses fixed weights `0.45 / 0.30 / 0.20 / 0.05` on
  `abl_v4` / `v5_large` / `abl_v3` / lexical with no temperature or offset
  calibration. Its Weighted F1 is nearly identical to the winner, but it is a
  less rigorous single-split blend and was not selected as final.
- **`cal_cv5_deberta_nli`** (`mode=logits`): single model, temperature `1.3876`,
  `b_eq=+0.30`, `b_neg=-0.80`.

### 4.6 Executed Kaggle notebook run (`notebooks/DiCoNLI_Improved_Colab.ipynb`)

Executed end-to-end on a Kaggle Tesla T4 (`fp32`, `N_FOLDS=5`, seed 42) and
logged to `experiments/experiment_log.csv` (`kaggle_nb_*` rows):

| Kaggle Run | Backbone / Blend | Accuracy | Weighted F1 | Macro F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `kaggle_nb_cv5_deberta_nli` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | 0.8500 | 0.8536 | 0.8314 | 0.9097 | 0.8773 |
| `kaggle_nb_cv5_tasksource_nli` | `sileod/deberta-v3-base-tasksource-nli` | 0.8258 | 0.8273 | 0.8077 | 0.9242 | 0.8556 |
| `kaggle_nb_cv5_roberta_nli` | `cross-encoder/nli-roberta-base` | 0.8182 | 0.8192 | 0.7974 | 0.9206 | 0.8520 |
| `kaggle_nb_ens_oof_cal` | OOF-calibrated ensemble of the 3 CV models above | 0.8485 | 0.8436 | 0.8217 | 0.9639 | 0.9025 |

Kaggle ensemble calibration: weights
`[0.3333, 0.3850, 0.2816]` (DeBERTa, tasksource, RoBERTa), temperatures
`[1.3345, 1.3448, 1.3666]`, `b_eq=-0.10`, `b_neg=-0.80`, OOF composite
`0.8717`. It scored below the local 4-model SLSQP ensemble mainly because it did
not include ModernBERT and used `fp32` T4 settings. Figure:
`docs/images/DiCoNLI_Improved_Colab/confusion_matrix.png`.

---

## 5. Final System Error Analysis (`ens_cv5_slsqp_check`)

Source: `experiments/ens_cv5_slsqp_check/error_analysis.md` and
`results/check/scores.json`.

### 5.1 Per-label metrics

| Label | Support | Predicted | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 174 | 185 | 0.8324 | 0.8851 | 0.8579 |
| `FORWARD_ENTAILMENT` | 190 | 192 | 0.9167 | 0.9263 | 0.9215 |
| `BACKWARD_ENTAILMENT` | 190 | 195 | 0.9026 | 0.9263 | 0.9143 |
| `NEGATIVE_OTHER` | 106 | 88 | 0.7500 | 0.6226 | 0.6804 |

### 5.2 Confusion matrix (rows = gold, columns = predicted)

| Gold \ Pred | `EQUIVALENCE` | `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | `NEGATIVE_OTHER` |
| :--- | ---: | ---: | ---: | ---: |
| `EQUIVALENCE` | 154 | 5 | 5 | 10 |
| `FORWARD_ENTAILMENT` | 7 | 176 | 1 | 6 |
| `BACKWARD_ENTAILMENT` | 7 | 1 | 176 | 6 |
| `NEGATIVE_OTHER` | 17 | 10 | 13 | 66 |

### 5.3 Findings

- **88 misclassified dev rows out of 660** (13.3% error rate).
- Top confusion pairs:
  1. `NEGATIVE_OTHER -> EQUIVALENCE` (17)
  2. `NEGATIVE_OTHER -> BACKWARD_ENTAILMENT` (13)
  3. `NEGATIVE_OTHER -> FORWARD_ENTAILMENT` (10)
  4. `EQUIVALENCE -> NEGATIVE_OTHER` (10)
  5. `FORWARD_ENTAILMENT -> EQUIVALENCE` (7), `BACKWARD_ENTAILMENT -> EQUIVALENCE` (7)
  6. `BACKWARD_ENTAILMENT -> NEGATIVE_OTHER` (6), `FORWARD_ENTAILMENT -> NEGATIVE_OTHER` (6)
  7. `EQUIVALENCE -> FORWARD_ENTAILMENT` (5), `EQUIVALENCE -> BACKWARD_ENTAILMENT` (5)
  8. Direction swaps `FWD <-> BWD` are rare: 1 error in each direction.
- `NEGATIVE_OTHER` accounts for 40 of 88 errors (45%): most are over-predicted as
  entailment/equivalence. `NEGATIVE_OTHER` recall (`0.6226`) is the main
  bottleneck.
- Error rows have lower lexical overlap than correct rows: mean Jaccard
  `0.272` vs `0.355`; mean `|word_len_diff|` `0.74` vs `1.13`.
- Directional consistency is strong: 266/277 pairs soft-consistent and 253/277
  hard-correct; remaining pair errors are mostly both directions mapped to the
  same wrong symmetric label (e.g., both `EQUIVALENCE`) or both to
  `NEGATIVE_OTHER`.
- Representative failure examples (`experiments/ens_cv5_slsqp_check/error_analysis.md`):
  - `NEGATIVE_OTHER -> EQUIVALENCE`: `Opens` vs `begins operation`,
    `Two young children` vs `Two small children`, `shaving` vs `is carving`.
  - `NEGATIVE_OTHER -> BACKWARD_ENTAILMENT`: `38` vs `to 39`,
    `over child` vs `over daughter`, `with Monaco win` vs `despite Monaco win`.
  - `EQUIVALENCE -> NEGATIVE_OTHER`: `on a beach` vs `at a shoreline`,
    `over police crackdown` vs `over police violence`.
  - `FORWARD_ENTAILMENT -> EQUIVALENCE`: `a chocolate bar` vs `a candy bar`,
    `A black car` vs `A black vehicle`.

---

## 6. Reproducibility

### 6.1 Environment and commands

Workspace runtime rules (`.agent/rules/runtime.md`): Windows 11 + PowerShell,
pre-created environment at `starter_kit/dicoNLI/`, run modules from repository
root with `.\starter_kit\dicoNLI\Scripts\python.exe -m ...`. Training scripts use
`common/` for data loading, seeding, and logging.

- Unit tests (no model download): `.\starter_kit\dicoNLI\Scripts\python.exe -m pytest tests/ -q` → 21 passed.
- Baselines: `python -m baselines.run_baseline --seed 42`.
- Lexical/XGB: `python -m models.train_lexical_gbdt --seed 42 --n_folds 5 --out_dir experiments/lexical_sym_cv5_seed42`.
- 5-fold neural models: `python -m models.train_diconli --arch equivariant --method EQ ... --n_folds 5 --save_logits --out_dir ...` (exact hyperparameters in `README.md` and each run's `config.json`).
- Ensemble: `python -m models.ensemble --run_dirs ... --calibrate_oof --mode probs --out_dir experiments/ens_cv5_slsqp_check`.
- Error analysis: `python -m models.error_analysis --predictions experiments/ens_cv5_slsqp_check/dev_predictions.csv --out experiments/ens_cv5_slsqp_check/error_analysis.md`.
- Final scoring: `python -m evaluation_functions --gold final_data/dev/dico_nli_dev_track1_reference.csv --predictions dev_predictions.csv --output-dir results/check`.
- Full Notebook walkthrough: `notebooks/DiCoNLI_Complete_Pipeline.ipynb` (self-contained; auto-detects Kaggle/Colab/local; no stored execution outputs in repo).

### 6.2 Tests covered (21)

- Data loading and Track 1 dev row count, reversal reciprocity, missing-column error.
- Equivariant head exact swap symmetry (with/without NLI logits), identical-input
  zero asymmetry, NLI label-order detection, masked CLS+mean pooling, symmetric
  JS loss.
- `REV_PERM` involution, consistency masking behavior, negative reverse
  augmentation, unique-pair record weights, pair grouping.
- Ensemble directional symmetry, output schema (`instance_id,label`), duplicate id
  rejection.

### 6.3 Committed artifacts and caveats

- All run configs, history CSVs, logits NPZ files, dev predictions, score reports,
  and error analyses are committed under `experiments/`.
- Model weight files (`*.pt`, `*.safetensors`, `*.bin`) are gitignored; retraining
  is required to reproduce weights deterministically (fixed seeds).
- `notebooks/DiCoNLI_Complete_Pipeline.ipynb` is the readable code counterpart of
  the CLI winner but has no stored outputs; the executed notebook artifacts in the
  repo are from `notebooks/DiCoNLI_Improved_Colab.ipynb` and
  `notebooks/DiCoNLI_DeBERTa_Colab.ipynb`.
- `docs/images/` contains training curves and confusion matrices from notebook runs.

---

## 7. Documentation Updated

As part of this final update:

- `README.md`: added final selected model summary, large-backbone experiment,
  all new exploratory ensembles, best calibration details, final submission
  verification, per-label/error summary, Complete Pipeline notebook section,
  expanded CLI reproduction commands, and artifact map.
- `FINAL_REPORT.md`: this consolidated report (new, repository root).
- `final_data/README.md`: added Track 1 usage notes, data statistics, reciprocal
  pair counts, and pointers to final artifacts.
- `trial_data/README.md`: added trial baseline summary table and project
  smoke-test usage notes.
- `evaluation_functions/README.md`: added project scoring integration, exact
  command for final verification, and final score values.
- `starter_kit/README.md`: added workspace/runtime integration notes and links to
  the project system and final results.

Official scorer code, data, and starter-kit code remain untouched.

---

## 8. Limitations and Future Work

1. **Small dev set:** all model comparison and final headline numbers are on 660
   dev rows (277 reversible pairs); differences of a few rows change metrics
   noticeably. Final test performance must be confirmed on hidden evaluation data.
2. **Exploratory ensemble selection:** although calibration is OOF-only, choosing
   among candidate ensembles (SLSQP, diverse, 3-arch, NLI2+lexical) used dev
   scores. `ens_prelim_check` also shows that fixed single-split blends can match
   Weighted F1 without OOF rigor, so it was excluded from final selection.
3. **`NEGATIVE_OTHER` remains weak:** F1 `0.6804`, recall `0.6226`; better negative
   sampling, entailment-calibrated thresholds, or targeted hard-negative training
   could improve it. The `b_neg=-0.50` offset already trades precision for recall.
4. **Large backbone did not help:** `DeBERTa-v3-large` single-split scored lower
   than the base NLI model; more epochs/tuning or parameter-efficient fine-tuning
   may close the gap, and large-model ensembling was not tested with 5-fold CV.
5. **Track 1 only:** the system is English-only; tracks 2–4 (Spanish, Basque,
   mixed-language) are not covered.
6. **Dev-only model selection:** test labels are unavailable; submission should
   apply the same OOF-fitted calibration to test logits without retuning on dev.
7. **Lexical model contributed ~0 weight** in the final SLSQP blend; its diversity
   was still useful in some exploratory blends (`ens_cv5_3arch`,
   `ens_cv5_nli2_lex`) but not in the winner.
8. **No stored training checkpoints:** weights are gitignored, so exact inference
   reproduction requires retraining 5-fold models (~GPU time) or saving weights
   externally.

---

## 9. Individual Contributions and AI Tool Declaration

### Individual contributions

| Name | Contribution |
| :--- | :--- |
| TODO | TODO |

*(Team members should fill in names and concrete contributions before final submission.)*

### AI tool use declaration

The baseline code, tests, and documentation in this repository were written with
the help of AI coding assistants (`opencode` and Gemini/Antigravity). Specifically,
AI assistance was used for implementing the $\mathbb{Z}_2$-equivariant
architecture, 5-fold CV training/calibration scripts, Kaggle/Colab notebook
automation, unit tests, final report aggregation, and documentation. The team is
responsible for reviewing all code and verifying all reported experimental
results before submission.

---

## 10. Complete Artifact Index

| Category | Path |
| :--- | :--- |
| Final dev predictions | `dev_predictions.csv` |
| Final score check | `results/check/scores.json`, `results/check/scores.txt` |
| Winner run | `experiments/ens_cv5_slsqp_check/` (`ensemble_config.json`, `dev_predictions.csv`, `scores/`, `error_analysis.md`) |
| Winner components | `experiments/cv5_eq_deberta_v3_base_nli/`, `experiments/cv5_eq_roberta_base_nli/`, `experiments/cv5_eq_modernbert_base/`, `experiments/lexical_sym_cv5_seed42/` |
| Other ensembles | `experiments/ens_cv5_3arch/`, `experiments/ens_cv5_nli2_lex/`, `experiments/ens_cv5_nli2_lex_lbfgs/`, `experiments/ens_prelim_check/`, `experiments/ens_cv5_diverse_oof_cal/`, `experiments/cal_cv5_deberta_nli/` |
| Ablations | `experiments/abl_v1_std_deberta_v3_base_mse/`, `experiments/abl_v2_std_deberta_v3_base_js_negaug_sym/`, `experiments/abl_v3_eq_deberta_v3_base/`, `experiments/abl_v4_eq_deberta_v3_base_nli/`, `experiments/v5_eq_deberta_v3_large_nli/` |
| Baselines | `experiments/baselines/majority_seed42/`, `experiments/baselines/tfidf_pair_lr_seed42/` |
| Experiment log | `experiments/experiment_log.csv` |
| Notebooks | `notebooks/DiCoNLI_Complete_Pipeline.ipynb`, `notebooks/DiCoNLI_Improved_Colab.ipynb`, `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` |
| Figures | `docs/images/DiCoNLI_DeBERTa_Colab/`, `docs/images/DiCoNLI_Improved_Colab/` |
| Tests | `tests/` (21 passing) |
| Documentation | `README.md`, `FINAL_REPORT.md`, `final_data/README.md`, `trial_data/README.md`, `evaluation_functions/README.md`, `starter_kit/README.md` |
