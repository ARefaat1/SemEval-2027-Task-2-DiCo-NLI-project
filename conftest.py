"""Pytest configuration.

The four legacy test modules below are superseded by the new test files and are
listed in `analysis/archive_plan.md` for archiving.  They are ignored until the
archive move is applied, so the local suite never needs torch and never depends
on the legacy code.
"""

from __future__ import annotations

collect_ignore = [
    "tests/test_final_epoch_reporting.py",
    "tests/test_grid_utils.py",
    "tests/test_output_format.py",
    "tests/test_train_masking.py",
]
