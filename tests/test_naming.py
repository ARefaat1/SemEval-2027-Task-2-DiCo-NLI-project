"""Local tests for run naming and configuration hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.naming import config_hash, make_run_name

REPO_ROOT = Path(__file__).resolve().parents[1]
KNOWN_LEGACY_NAME = "C-mdeb-t1-s42-lam0p1-lr1e5-e3-b16-G01"
KNOWN_ENTRY = {
    "method": "C",
    "backbone": "mdeb",
    "track": 1,
    "seed": 42,
    "lam": 0.1,
    "lr": 1e-5,
    "epochs": 3,
    "batch_size": 16,
    "trial": "G01",
}


def test_run_names_have_no_dots():
    entries = [
        {**KNOWN_ENTRY, "method": "A", "lam": 0.1},
        {**KNOWN_ENTRY, "method": "B", "lam": 0.5},
        {**KNOWN_ENTRY, "lam": 1.0, "lr": 2e-5},
    ]
    for entry in entries:
        assert "." not in make_run_name(entry)


def test_known_legacy_run_name_is_reproduced():
    assert make_run_name(KNOWN_ENTRY) == KNOWN_LEGACY_NAME


def test_known_legacy_name_matches_existing_folder_if_present():
    folder = REPO_ROOT / "experiments" / KNOWN_LEGACY_NAME
    if not folder.is_dir():
        pytest.skip("No legacy grid run folder exists in this checkout yet")
    assert folder.name == make_run_name(KNOWN_ENTRY)


def test_method_a_and_b_ignore_lam():
    first = {**KNOWN_ENTRY, "method": "A", "lam": 0.1}
    second = {**KNOWN_ENTRY, "method": "A", "lam": 5.0}
    assert make_run_name(first) == make_run_name(second)
    assert "-lam0-" in make_run_name(first)


def test_config_hash_is_stable_and_changes_with_lam():
    first = dict(KNOWN_ENTRY)
    second = dict(KNOWN_ENTRY)
    changed = {**KNOWN_ENTRY, "lam": 0.5}
    assert config_hash(first) == config_hash(second)
    assert config_hash(first) != config_hash(changed)
    metadata = {**KNOWN_ENTRY, "status": "planned", "config_hash": "abc123"}
    assert config_hash(first) == config_hash(metadata)
