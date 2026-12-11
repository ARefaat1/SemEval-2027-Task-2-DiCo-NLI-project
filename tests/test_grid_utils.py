from pathlib import Path

import pytest

from configs.grid_utils import (
    config_hash,
    encode_lam,
    encode_lr,
    load_grid,
    make_run_name,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_PATH = REPO_ROOT / "configs" / "sweep_track1_grid.yaml"


@pytest.fixture(scope="module")
def grid():
    return load_grid(GRID_PATH)


def test_grid_has_eighteen_trials(grid):
    trials = grid["trials"]
    assert len(trials) == 18
    assert [trial["trial_id"] for trial in trials] == [
        f"G{index:02d}" for index in range(1, 19)
    ]


def test_grid_order_and_values(grid):
    trials = grid["trials"]
    assert [trial["lam"] for trial in trials[:6]] == [0.1] * 6
    assert [trial["lam"] for trial in trials[6:12]] == [0.5] * 6
    assert [trial["lam"] for trial in trials[12:]] == [1.0] * 6
    assert all(trial["method"] == "C" for trial in trials)
    assert all(trial["batch_size"] == 16 for trial in trials)
    assert all(trial["seed"] == 42 for trial in trials)


def test_run_names_are_dot_free(grid):
    for trial in grid["trials"]:
        assert "." not in make_run_name(trial)


def test_encoding_helpers():
    assert encode_lam(0.1) == "0p1"
    assert encode_lr(2e-5) == "2e5"
    assert encode_lr(1e-5) == "1e5"
    assert encode_lr(3e-5) == "3e5"


def test_config_hash_is_stable_and_selective(grid):
    trial = grid["trials"][0]
    assert config_hash(trial) == config_hash(dict(trial))
    changed = dict(trial)
    changed["seed"] = 43
    assert config_hash(trial) != config_hash(changed)
    metadata = dict(trial)
    metadata["status"] = "completed"
    metadata["config_hash"] = "abc123"
    assert config_hash(trial) == config_hash(metadata)
