"""Official-scorer wrapper.  This module never imports torch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .config import REPO_ROOT, SCORER_TIMEOUT_SECONDS


def score_predictions(
    predictions_csv: str | Path,
    reference_csv: str | Path,
    output_dir: str | Path,
) -> subprocess.CompletedProcess[str]:
    """Run the repository scorer and return its completed process."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "evaluation_functions",
        "--gold",
        str(reference_csv),
        "--predictions",
        str(predictions_csv),
        "--output-dir",
        str(output_dir),
    ]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=SCORER_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Official scorer failed with exit code "
            f"{completed.returncode}.\nSTDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
    return completed


def read_scores(output_dir: str | Path) -> dict[str, float]:
    """Read the five reported metric values from the scorer's JSON file."""
    payload = json.loads((Path(output_dir) / "scores.json").read_text(encoding="utf-8"))
    return {
        "weighted_f1": payload["classification"]["weighted_f1"],
        "macro_f1": payload["classification"]["macro_f1"],
        "accuracy": payload["classification"]["accuracy"],
        "soft_cons": payload["consistency"]["soft_cons"],
        "hard_cons": payload["consistency"]["hard_cons"],
    }
