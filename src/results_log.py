"""Strict append-only experiment-log helper.  This module never imports torch."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

LOG_COLUMNS = [
    "timestamp",
    "run_name",
    "track",
    "method",
    "backbone",
    "seed",
    "lam",
    "lr",
    "epochs",
    "batch_size",
    "max_length",
    "dev_weighted_f1",
    "dev_soft_cons",
    "dev_hard_cons",
    "dev_macro_f1",
    "dev_accuracy",
    "config_path",
    "predictions_path",
]


def read_header(log_path: str | Path) -> list[str]:
    """Read the existing CSV header, or the known default header."""
    path = Path(log_path)
    if not path.is_file() or path.stat().st_size == 0:
        return list(LOG_COLUMNS)
    with path.open("r", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), list(LOG_COLUMNS))
    return header


def append_row(log_path: str | Path, row_dict: Mapping[str, Any]) -> None:
    """Append one row, creating the header only when the file is absent."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0

    if exists:
        header = read_header(path)
        if set(row_dict) != set(header):
            missing = sorted(set(header) - set(row_dict))
            extra = sorted(set(row_dict) - set(header))
            raise ValueError(
                "Experiment-log row keys do not match the existing header. "
                f"Missing={missing}; extra={extra}"
            )
    else:
        header = list(row_dict.keys())

    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerow({column: row_dict[column] for column in header})
