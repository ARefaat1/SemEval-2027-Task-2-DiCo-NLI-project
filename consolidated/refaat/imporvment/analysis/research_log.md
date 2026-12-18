# Research Log

Note: The four DeBERTa entries below correspond to rows 4-7 of
`experiments/experiment_log.csv`; those rows were transcribed from the
notebook's embedded experiment-log output.

## 2026-12-09  majority baseline (seed 42)
- Type: experiment
- Run name: majority_seed42
- Settings: method=majority; seed=42; model=none; lr/epochs/batch_size/max_length/warmup/wd empty in experiment_log.csv
- Result: weighted_f1=0.12869875222816402; soft_cons=0.0; hard_cons=0.0; macro_f1=0.11176470588235295; accuracy=0.2878787878787879
- Source: experiments/experiment_log.csv (row 2); experiments/baselines/majority_seed42/scores/scores.json; scores.txt (0.128698752228 / 0.000000000000 / 0.000000000000)
- Status: complete
- Notes: CPU-only majority baseline; dev_predictions.csv and scores are present.

## 2026-12-09  TF-IDF pair LR baseline (seed 42)
- Type: experiment
- Run name: tfidf_pair_lr_seed42
- Settings: method=tfidf_pair_lr; seed=42; model=none; lr/epochs/batch_size/max_length/warmup/wd empty in experiment_log.csv
- Result: weighted_f1=0.5494947156162212; soft_cons=0.8339350180505415; hard_cons=0.5776173285198556; macro_f1=0.5259818991244261; accuracy=0.5545454545454546
- Source: experiments/experiment_log.csv (row 3); experiments/baselines/tfidf_pair_lr_seed42/scores/scores.json; scores.txt (0.549494715616 / 0.833935018051 / 0.577617328520)
- Status: complete
- Notes: CPU-only TF-IDF pair baseline; dev_predictions.csv and scores are present.

## 2026-12-10  DeBERTa method C, 3 epochs (attempt 1)
- Type: experiment
- Run name: deberta_C_track1_seed42_lam1
- Settings: method=C; lam=1.0; seed=42; model=microsoft/mdeberta-v3-base; lr=2e-5; epochs=3; batch_size=16; max_length=128; warmup/wd not recorded for this attempt
- Result: weighted_f1=0.745166; soft_cons=0.891697; hard_cons=0.819495; macro_f1=0.705080; accuracy=0.759091
- Source: notebooks/DiCoNLI_DeBERTa_Colab.ipynb (embedded experiment-log output); README.md (rounded table)
- Status: lost (no config.json, dev_predictions.csv, history.csv, or scores in repo; later attempts reused the same output directory and overwrote artifacts)
- Notes: Shares its run name with the other three attempts.

## 2026-12-10  DeBERTa method C, 5 epochs (attempt 2)
- Type: experiment
- Run name: deberta_C_track1_seed42_lam1
- Settings: method=C; lam=1.0; seed=42; model=microsoft/mdeberta-v3-base; lr=2e-5; epochs=5; batch_size=16; max_length=128; warmup/wd not recorded in the log row
- Result: weighted_f1=0.767838; soft_cons=0.884477; hard_cons=0.823105; macro_f1=0.736392; accuracy=0.777273
- Source: notebooks/DiCoNLI_DeBERTa_Colab.ipynb (embedded experiment-log output); README.md (rounded table)
- Status: lost (artifacts overwritten by attempts 3 and 4; no files in repo)
- Notes: Same metrics as attempt 4.

## 2026-12-10  DeBERTa method C, 30 epochs, lr 1e-5 (attempt 3)
- Type: experiment
- Run name: deberta_C_track1_seed42_lam1
- Settings: method=C; lam=1.0; seed=42; model=microsoft/mdeberta-v3-base; lr=1e-5; epochs=30; batch_size=16; max_length=128; warmup/wd not recorded
- Result: weighted_f1=0.797102; soft_cons=0.913357; hard_cons=0.848375; macro_f1=0.769669; accuracy=0.803030
- Source: notebooks/DiCoNLI_DeBERTa_Colab.ipynb (embedded experiment-log output); README.md (rounded table)
- Status: lost (artifacts overwritten by attempt 4; no files in repo)
- Notes: Best logged DeBERTa metrics, but not the primary reported run.

## 2026-12-10  DeBERTa method C, 5 epochs (attempt 4, latest)
- Type: experiment
- Run name: deberta_C_track1_seed42_lam1
- Settings: method=C; lam=1.0; seed=42; model=microsoft/mdeberta-v3-base; lr=2e-5; epochs=5; batch_size=16; max_length=128; warmup_ratio=0.1; wd=1e-5 (notebook config output)
- Result: weighted_f1=0.767838; soft_cons=0.884477; hard_cons=0.823105; macro_f1=0.736392; accuracy=0.777273
- Source: notebooks/DiCoNLI_DeBERTa_Colab.ipynb (embedded experiment-log output); README.md ("Run summary")
- Status: incomplete (README says artifacts were written to Drive; they are not in the repo)
- Notes: This is the run summarized in README; best epoch 3 selected by dev HardCons.

## 2026-12-11  Documentation audit and research log established
- Type: documentation
- Run name: none
- Settings: none
- Result: none
- Source: analysis/documentation_audit.md; README.md
- Status: complete
- Notes: Backfilled run records from repo files; added naming convention and decisions/limitations notes.

## 2026-12-11  Track 1 method-C grid pre-registered (18 configs)
- Type: planning
- Run name: track1-C-grid
- Settings: 18 trials; lam in [0.1, 0.5, 1.0]; lr in [1e-5, 2e-5, 3e-5]; epochs in [3, 5]; batch_size=16; seed=42; model=microsoft/mdeberta-v3-base; method=C; track=1
- Result: pending; selection metric is dev weighted F1; also report dev soft consistency, dev hard consistency, dev macro F1, and dev accuracy; measured wall-clock TBD after G01
- Source: configs/sweep_track1_grid.yaml; notebooks/grid_search_track1.ipynb
- Status: planned
- Notes: Dev only. Test labels are not used. No automatic winner promotion.

## 2026-12-12  Repository cleanup and final-epoch pipeline

- Type: documentation and code cleanup
- Run name: none
- Settings: none
- Result: created `src/` modules for config, data, naming, model, training, scoring, and append-only logging; replaced the baseline implementation; added Colab notebooks 00-03; rewrote the README and requirements
- Files moved: none executed; `analysis/archive_plan.md` proposes legacy moves into `archive/2026-legacy/`
- Files rewritten: `.gitignore`, `requirements.txt`, `README.md`, `baselines/run_baseline.py`, `tests/test_data.py`
- Files added: `src/*`, `tests/test_naming.py`, `tests/test_grid.py`, `tests/test_loss.py`, `tests/test_final_epoch.py`, `pytest.ini`, `conftest.py`, notebooks 00-03, `analysis/cleanup_inventory.md`, `analysis/archive_plan.md`, `analysis/experiments_hashes_pre_cleanup.md`
- Grid: all 18 trial values unchanged; run names reproduce the legacy format exactly for all 18 trials; the YAML round trip is byte-identical
- Reporting rule change: dev reporting is now final-epoch only; there is no best-epoch selection by a dev metric
- Existing results: `experiments/experiment_log.csv` and both baseline run folders were not modified
- Source: `analysis/cleanup_inventory.md`; `README.md`; `src/`
- Status: complete
