# DiCo-NLI Trial Data Bundle

The trial data folder contains the trial data produced for DICO-NLI task.

## Organizer Source

- `trial_dataset.json`: grouped organizer JSON with 461 source pairs selected from the 500-pair stratified translation experiment.
- Label distribution: 86 `EQUIVALENCE`, 125 `FORWARD_ENTAILMENT`, 125 `BACKWARD_ENTAILMENT`, and 125 `NEGATIVE_OTHER`.
- Each pair contains accepted `en`, `es`, and `eu` text fields and metadata tracing the pair to the original PhrasIS source and accepted translation candidate.
- Spanish and Basque candidates were selected with an exact-collapse filter reject a source pair if either target language has no non-collapsed candidate.
- `trial_translation_audit.json` and `trial_translation_audit.md` summarize the accepted translation audit. The accepted trial has zero collapsed Spanish or Basque pairs.

## Track Files

For each `track1` to `track4`, the bundle contains:

- `*_participant_labeled.csv`: trial/train-style participant file with labels.
- `*_participant_unlabeled.csv`: test-style participant file without labels.
- `*_hidden_gold.csv`: fixed hidden gold file consumed by the scorer.
- `*_submission_template.csv`: minimal `instance_id,label` submission template.

Track definitions:

- `track1`: English monolingual.
- `track2`: Spanish monolingual.
- `track3`: Basque monolingual.
- `track4`: mixed cross-language pairs only.

## Baselines

`baselines/random/` and `baselines/majority/` contain naive participant submission files and scorer outputs. `baselines/baseline_summary.json` summarizes weighted F1, SoftCons, and HardCons for each track.

### Trial Baseline Summary (seed 2027)

| System | Track | Instances | Weighted F1 | SoftCons | HardCons |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `majority` | 1 | 797 | 0.1498 | 0.0000 | 0.0000 |
| `majority` | 2 | 797 | 0.1498 | 0.0000 | 0.0000 |
| `majority` | 3 | 797 | 0.1498 | 0.0000 | 0.0000 |
| `majority` | 4 | 4,782 | 0.1498 | 0.0000 | 0.0000 |
| `random` | 1 | 797 | 0.2696 | 0.2083 | 0.0774 |
| `random` | 2 | 797 | 0.2549 | 0.2440 | 0.0952 |
| `random` | 3 | 797 | 0.2257 | 0.2054 | 0.0625 |
| `random` | 4 | 4,782 | 0.2542 | 0.1855 | 0.0605 |

## Project Usage Notes

The team's Track 1 system is trained and evaluated on `final_data/`, **not** on
`trial_data/`. The trial bundle is used only as an optional smoke-test input to
verify environment/setup and starter-kit plumbing. The project's main baselines
on final Track 1 dev are implemented in `baselines/run_baseline.py`
(`majority_seed42`: Weighted F1 `0.1287`, SoftCons `0.0000`, HardCons `0.0000`;
`tfidf_pair_lr_seed42`: Weighted F1 `0.5495`, SoftCons `0.8339`, HardCons `0.5776`)
and recorded under `experiments/baselines/`.

See `FINAL_REPORT.md` in the repository root for the full experiment summary and
final result.
