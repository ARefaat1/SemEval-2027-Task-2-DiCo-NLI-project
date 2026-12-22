# DiCo-NLI Final Training And Development Data

This folder contains the public training and development data for SemEval 2027
Task 2 DiCo-NLI.

The evaluation test files and test gold labels are not included here. They will
be released through the official evaluation process.

The zip files in this folder are convenience packages with the same contents as
the corresponding `train/` and `dev/` folders:

```text
final_data_train.zip
final_data_dev.zip
```

## Files

Each split has one set of files per track:

```text
dico_nli_<split>_<track>_participant_labeled.csv
dico_nli_<split>_<track>_submission_template.csv
dico_nli_<split>_<track>_reference.csv
```

Use `participant_labeled.csv` files for training, development, and local
experiments. Use `submission_template.csv` as the required prediction format.
Use `reference.csv` with the official scorer when evaluating local predictions.

The reference files contain the additional `reverse_pair_id` field needed to
compute the official directional consistency metrics.

## Splits

| Split | Track 1 | Track 2 | Track 3 | Track 4 |
|-------|--------:|--------:|--------:|--------:|
| Train | 3042 | 3042 | 3042 | 18252 |
| Dev | 660 | 660 | 660 | 3960 |

## Official Local Scoring

Example for Track 1 development predictions from a Python 3.10+ environment:

```bash
python3 -m evaluation_functions \
  --gold final_data/dev/dico_nli_dev_track1_reference.csv \
  --predictions results/my_dev_track1_predictions.csv \
  --output-dir results/dev_track1_scores
```

Prediction files must contain exactly two columns: `instance_id,label`.

## Project Usage Notes (Track 1 English System)

This repository implements a Track 1 (English) system only. The canonical files
used by every project script and notebook are:

```text
final_data/train/dico_nli_train_track1_reference.csv
final_data/dev/dico_nli_dev_track1_reference.csv
```

Why the `*_reference.csv` files: they include `reverse_pair_id`, which is needed
to (a) group reciprocal `(text1, text2)` / `(text2, text1)` pairs into the same
`StratifiedGroupKFold` fold during 5-fold CV and (b) run the official scorer for
`SoftCons` / `HardCons`. `instance_id`, `pair_id`, and `reverse_pair_id` are never
model features.

Track 1 data statistics:

| Split | Rows | Reciprocal pairs / groups | `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` | `EQUIVALENCE` | `NEGATIVE_OTHER` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3,042 | 1,760 groups (1,282 reciprocal pairs) | 881 | 881 | 802 | 478 |
| Dev | 660 | 277 reversible pairs | 190 | 190 | 174 | 106 |

Reference columns are
`instance_id,pair_id,text1_lang,text2_lang,text1,text2,reverse_pair_id,label`.
The `reverse_pair_id` of a reversible row points to its reciprocal `instance_id`
and back; about 554 dev rows (277 pairs) are reversible. The model input columns
are `text1` and `text2`; labels are restricted to the four accepted labels above.

Final project artifacts associated with this data:

- `dev_predictions.csv` (repo root) — final Track 1 dev predictions
  (`ens_cv5_slsqp_check`), exactly `instance_id,label`.
- `results/check/scores.json` and `results/check/scores.txt` — official scorer
  output for the root prediction file: Weighted F1 `0.8639`, SoftCons `0.9603`,
  HardCons `0.9134`, Accuracy `0.8667` (572/660), Macro F1 `0.8435`.
- `experiments/` — all training/evaluation artifacts and the experiment log.

See the repository-root `README.md` and `FINAL_REPORT.md` for the full system
description and results.
