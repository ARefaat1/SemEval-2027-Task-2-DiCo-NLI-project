"""Grid-file and run-folder helpers.  This module never imports torch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from .naming import make_run_name

GRID_HEADER = (
    "# Pre-registered grid, track 1, method C, dev only. "
    "Selection is on dev weighted F1. Written before any run.\n"
)


def load_grid(path: str | Path) -> dict[str, Any]:
    """Load a grid YAML file and require a ``trials`` list."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict) or "trials" not in payload:
        raise ValueError(f"Grid file has no 'trials' list: {path}")
    return payload


class _IndentedDumper(yaml.SafeDumper):
    """Dumper that indents block sequences, matching the checked-in grid file."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def write_grid(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write a grid YAML file with its stable comment header."""
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write(GRID_HEADER)
        yaml.dump(
            dict(payload),
            handle,
            Dumper=_IndentedDumper,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
            indent=2,
        )


def run_dir(results_root: str | Path, entry: Mapping[str, Any]) -> Path:
    """Return the output directory for one grid or manual trial."""
    return Path(results_root) / make_run_name(entry)


def scores_txt(results_root: str | Path, entry: Mapping[str, Any]) -> Path:
    """Return the marker path that means a run is complete."""
    return run_dir(results_root, entry) / "scores" / "scores.txt"


def has_scores(results_root: str | Path, entry: Mapping[str, Any]) -> bool:
    """Return whether a trial already has the scorer's text output."""
    return scores_txt(results_root, entry).is_file()
