# Notebook inventory (read-only review, 2026-12-12)

The rewritten `notebooks/grid_search_track1.ipynb` is the only active notebook in the new flow. It uses `configs/grid_utils.py`, `configs/run_trial.py`, and `common/data.py` from the branch it clones (`refaat/imporvment`). It does not import `src/`.

## Notebooks

| File | Used by grid notebook? | Reason |
|---|---|---|
| `notebooks/grid_search_track1.ipynb` | yes | The notebook being rewritten; the only active notebook. |
| `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | no | Single-run DeBERTa notebook. Kept as-is per instruction. |
| `notebooks/00_setup_colab.ipynb` | no | Earlier setup notebook; superseded. Archive proposal only. |
| `notebooks/01_smoke_test_colab.ipynb` | no | Earlier smoke test; superseded. Archive proposal only. |
| `notebooks/02_grid_search_colab.ipynb` | no | Earlier grid flow built on `src/`; superseded by the rewritten grid notebook. Archive proposal only. |
| `notebooks/03_compare_results.ipynb` | no | Earlier comparison notebook built on `src/`; superseded. Archive proposal only. |

## src/ files

| File | Used by grid notebook? | Reason |
|---|---|---|
| `src/__init__.py` | no | Package marker for the local `src/` rewrite; the grid notebook uses `configs/` and `common/`. |
| `src/config.py` | no | Local results-root/path config; the notebook sets its own `DICO_RESULTS_ROOT` and uses `configs/grid_utils.py`. |
| `src/data.py` | no | Track 1 loader for the local rewrite; the branch trainer uses `common/data.py`. |
| `src/naming.py` | no | Run-name and hash helpers; the notebook uses `configs.grid_utils.make_run_name` and `config_hash` to keep the legacy run names. |
| `src/seeds.py` | no | Seeding helper for `src/train.py`; the branch trainer uses `common/seeds.py`. |
| `src/model.py` | no | Torch model and consistency loss; the kernel must not import torch. |
| `src/scoring.py` | no | Scorer subprocess wrapper; the branch trainer scores its own dev predictions. |
| `src/results_log.py` | no | Append-only log helper; the notebook uses `configs.grid_utils.append_log_row`. |
| `src/grid.py` | no | Grid/YAML helpers for the local rewrite; the notebook uses `configs/grid_utils.py`. |
| `src/cli.py` | no | CLI for the local rewrite; the notebook calls `configs.run_trial` directly. |
| `src/train.py` | no | Alternative training entry point; the cloned branch does not contain it, so the notebook cannot call it. |

`src/__pycache__/` contains only generated `.pyc` files and is not part of the archive proposal.
