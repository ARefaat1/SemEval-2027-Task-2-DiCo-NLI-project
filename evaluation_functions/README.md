# DiCo-NLI Evaluation Functions

This folder contains the dependency-free scorer for fixed DiCo-NLI CSV files.
It is intended for local validation, starter kits, CI, and CodaBench scoring containers.

The scorer requires Python 3.10 or newer.

The scorer is intentionally agnostic to track construction. Tracks are produced
beforehand by `participant_dataset_production`; the evaluator compares a fixed
reference CSV with a participant prediction CSV.

## Reference CSV

The reference file must contain at least these columns:

```text
instance_id,pair_id,reverse_pair_id,label
```

It may contain extra organizer/debug columns such as `text1_lang`, `text2_lang`,
`text1`, and `text2`; the scorer ignores them.

`reverse_pair_id` is empty for instances that do not participate in consistency
metrics, such as `NEGATIVE_OTHER`. For reversible labels, it must point to the
reciprocal `instance_id`, and that reciprocal row must point back.

Accepted labels:

```text
EQUIVALENCE
FORWARD_ENTAILMENT
BACKWARD_ENTAILMENT
NEGATIVE_OTHER
```

## Prediction CSV

Participant submissions must contain exactly:

```text
instance_id,label
```

The prediction file must contain one prediction for every reference
`instance_id`, with no duplicates and no unknown ids.

## Official Scores

The scorer reports the three main task scores:

- `weighted_f1`: weighted F1 over all four labels.
- `soft_cons`: prediction-level directional compatibility over reciprocal
  reverse pairs.
- `hard_cons`: strict paired correctness over reciprocal reverse pairs.

It also returns diagnostic information: macro-F1, accuracy, per-label
precision/recall/F1, confusion matrix, reversible-pair counts, and a bounded list
of pair-level errors.

## CLI Usage

```bash
python3 -m evaluation_functions \
  --gold gold.csv \
  --predictions predictions.csv \
  --output-dir scores
```

This writes:

- `scores/scores.json`: complete structured report;
- `scores/scores.txt`: compact key-value output for competition platforms.

## CodaBench Directory Mode

```bash
python3 -m evaluation_functions \
  --reference-dir /app/input/ref \
  --submission-dir /app/input/res \
  --output-dir /app/output
```

By default this expects:

- `/app/input/ref/gold.csv`
- `/app/input/res/predictions.csv`

Use `--gold-filename` and `--prediction-filename` to customize those names.

## Validation Policy

The scorer rejects malformed submissions before scoring. Rejection conditions
include:

- invalid, missing, or duplicate reference/prediction identifiers;
- invalid labels;
- non-reciprocal `reverse_pair_id` links;
- incompatible reverse labels;
- missing prediction columns;
- unexpected prediction columns;
- duplicate prediction `instance_id` values;
- missing predictions;
- predictions for unknown instances;
- empty files or empty prediction rows;
- NUL bytes or oversized files.

## Modules

- `labels.py`: official label inventory and reversal operator.
- `io.py`: fixed reference and prediction loading.
- `validation.py`: reference and prediction validation.
- `metrics.py`: pure metric computation.
- `scorer.py`: orchestration and output writing.
- `templates.py`: minimal prediction-template generation.
- `aggregation.py`: optional cross-track macro-average helpers.
- `cli.py`: command-line and CodaBench entry point.

## Project Scoring Integration

All project trainers (`baselines/run_baseline.py`, `models/train_deberta.py`,
`models/train_diconli.py`, `models/ensemble.py`) and notebooks score Track 1 dev
predictions with this package, writing `scores/scores.json` and
`scores/scores.txt` inside each run directory. Metric semantics used throughout
the project:

- `weighted_f1`: official headline classification score over all four labels.
- `soft_cons`: fraction of reversible pairs whose directionally-mapped prediction
  distributions/top labels are compatible under `REV_PERM`.
- `hard_cons`: fraction of reversible pairs where both rows are predicted
  correctly with consistent direction.

For the final selected model (`ens_cv5_slsqp_check`), the root
`dev_predictions.csv` was scored against
`final_data/dev/dico_nli_dev_track1_reference.csv` with:

```powershell
.\starter_kit\dicoNLI\Scripts\python.exe -m evaluation_functions `
  --gold final_data/dev/dico_nli_dev_track1_reference.csv `
  --predictions dev_predictions.csv `
  --output-dir results/check
```

Output (`results/check/scores.txt`):

```text
weighted_f1: 0.863936163838
soft_cons: 0.960288808664
hard_cons: 0.913357400722
```

Additional diagnostics in `results/check/scores.json`: Macro F1 `0.8435`,
Accuracy `0.8667` (572/660), 277 reversible pairs, 266 soft-consistent pairs, and
253 hard-correct pairs. The same score report exists at
`experiments/ens_cv5_slsqp_check/scores/`.
