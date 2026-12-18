# Archive plan: 2026 cleanup (proposal only)

Nothing here has been moved or deleted. Every command uses `-WhatIf` and is safe to review. Run the real commands yourself after review.

The destination keeps each file's original relative path under `archive/2026-cleanup/`. No file under `experiments/` is included.

## Create destination folders first

```powershell
New-Item -ItemType Directory -Force -Path 'archive/2026-cleanup/notebooks' | Out-Null
New-Item -ItemType Directory -Force -Path 'archive/2026-cleanup/src' | Out-Null
```

## Proposed moves (`-WhatIf` only)

```powershell
Move-Item -WhatIf -Path 'notebooks/00_setup_colab.ipynb' -Destination 'archive/2026-cleanup/notebooks/00_setup_colab.ipynb'
Move-Item -WhatIf -Path 'notebooks/01_smoke_test_colab.ipynb' -Destination 'archive/2026-cleanup/notebooks/01_smoke_test_colab.ipynb'
Move-Item -WhatIf -Path 'notebooks/02_grid_search_colab.ipynb' -Destination 'archive/2026-cleanup/notebooks/02_grid_search_colab.ipynb'
Move-Item -WhatIf -Path 'notebooks/03_compare_results.ipynb' -Destination 'archive/2026-cleanup/notebooks/03_compare_results.ipynb'
Move-Item -WhatIf -Path 'src/__init__.py' -Destination 'archive/2026-cleanup/src/__init__.py'
Move-Item -WhatIf -Path 'src/config.py' -Destination 'archive/2026-cleanup/src/config.py'
Move-Item -WhatIf -Path 'src/data.py' -Destination 'archive/2026-cleanup/src/data.py'
Move-Item -WhatIf -Path 'src/naming.py' -Destination 'archive/2026-cleanup/src/naming.py'
Move-Item -WhatIf -Path 'src/seeds.py' -Destination 'archive/2026-cleanup/src/seeds.py'
Move-Item -WhatIf -Path 'src/model.py' -Destination 'archive/2026-cleanup/src/model.py'
Move-Item -WhatIf -Path 'src/scoring.py' -Destination 'archive/2026-cleanup/src/scoring.py'
Move-Item -WhatIf -Path 'src/results_log.py' -Destination 'archive/2026-cleanup/src/results_log.py'
Move-Item -WhatIf -Path 'src/grid.py' -Destination 'archive/2026-cleanup/src/grid.py'
Move-Item -WhatIf -Path 'src/cli.py' -Destination 'archive/2026-cleanup/src/cli.py'
Move-Item -WhatIf -Path 'src/train.py' -Destination 'archive/2026-cleanup/src/train.py'
```
