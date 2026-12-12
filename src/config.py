"""Static paths, labels, and defaults for the Track 1 project."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(
    os.environ.get("DICO_RESULTS_ROOT", str(REPO_ROOT / "experiments"))
).expanduser().resolve()
TRACK_DIR = REPO_ROOT / "final_data"

LABELS = [
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]
REV_INDEX = [0, 2, 1, 3]
MODEL_SHORT = {
    "microsoft/mdeberta-v3-base": "mdeb",
    "xlm-roberta-base": "xlmr",
}

DEFAULTS = {
    "lam": 1.0,
    "seed": 42,
    "lr": 2e-5,
    "epochs": 3,
    "batch_size": 16,
    "max_length": 128,
    "warmup": 0.1,
    "weight_decay": 1e-5,
    "amp": False,
    "save_model": False,
}

SCORER_TIMEOUT_SECONDS = 1800
