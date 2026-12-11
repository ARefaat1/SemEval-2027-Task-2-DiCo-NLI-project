# Paper Draft Notes

## Decisions and limitations

- **Lambda selection.** No lambda sweep is recorded in the repository. All four
  method-C attempts in the notebook log use `lam=1.0`. The notebook only
  recommends trying `{0.1, 0.5, 1.0, 2.0}`. Which dev runs informed the choice
  is to be confirmed.
- **Epoch selection.** `models/train_deberta.py` and the notebook save the epoch
  with the highest dev HardCons (`models/train_deberta.py:445-449`). For the
  reported 5-epoch run, the best epoch was 3.
- **Lost or overwritten outputs.** All four DeBERTa attempts wrote to
  `deberta_C_track1_seed42_lam1`; later attempts overwrote earlier artifacts.
  The 3-epoch and 30-epoch attempts survive only as notebook log rows, with no
  config/history/scores files in the repository. They are not the primary
  reported result.
- **Single-seed results.** Every DeBERTa result recorded in the repository is
  seed 42 only; no seed 43 or 44 runs are recorded. The baselines are also seed
  42.
- **Dev selection bias and pending test.** Dev was used for checkpoint selection
  and model comparison, so dev scores are not unbiased. Test evaluation is
  pending: `final_data/README.md` states that the test files and gold labels are
  not included.
- **Ablations A and B.** Methods A and B are defined and commands are documented
  in `README.md`, but no A/B run folders, log rows, or score files exist.
