"""Guard the pre-registered 18-trial Track 1 grid and its YAML formatting."""

from __future__ import annotations

from pathlib import Path

from src.grid import load_grid, write_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_PATH = REPO_ROOT / "configs" / "sweep_track1_grid.yaml"
MODEL = "microsoft/mdeberta-v3-base"

# (trial_id, lam, lr, epochs, batch_size, seed, model, track), in file order.
EXPECTED_TRIALS = [
    ("G01", 0.1, 1e-05, 3, 16, 42, MODEL, 1),
    ("G02", 0.1, 1e-05, 5, 16, 42, MODEL, 1),
    ("G03", 0.1, 2e-05, 3, 16, 42, MODEL, 1),
    ("G04", 0.1, 2e-05, 5, 16, 42, MODEL, 1),
    ("G05", 0.1, 3e-05, 3, 16, 42, MODEL, 1),
    ("G06", 0.1, 3e-05, 5, 16, 42, MODEL, 1),
    ("G07", 0.5, 1e-05, 3, 16, 42, MODEL, 1),
    ("G08", 0.5, 1e-05, 5, 16, 42, MODEL, 1),
    ("G09", 0.5, 2e-05, 3, 16, 42, MODEL, 1),
    ("G10", 0.5, 2e-05, 5, 16, 42, MODEL, 1),
    ("G11", 0.5, 3e-05, 3, 16, 42, MODEL, 1),
    ("G12", 0.5, 3e-05, 5, 16, 42, MODEL, 1),
    ("G13", 1.0, 1e-05, 3, 16, 42, MODEL, 1),
    ("G14", 1.0, 1e-05, 5, 16, 42, MODEL, 1),
    ("G15", 1.0, 2e-05, 3, 16, 42, MODEL, 1),
    ("G16", 1.0, 2e-05, 5, 16, 42, MODEL, 1),
    ("G17", 1.0, 3e-05, 3, 16, 42, MODEL, 1),
    ("G18", 1.0, 3e-05, 5, 16, 42, MODEL, 1),
]


def _row(trial: dict) -> tuple:
    return (
        trial["trial_id"],
        trial["lam"],
        trial["lr"],
        trial["epochs"],
        trial["batch_size"],
        trial["seed"],
        trial["model"],
        trial["track"],
    )


def test_grid_still_has_the_eighteen_pre_registered_trials():
    trials = load_grid(GRID_PATH)["trials"]
    assert [_row(trial) for trial in trials] == EXPECTED_TRIALS


def test_grid_round_trip_is_byte_identical(tmp_path):
    payload = load_grid(GRID_PATH)
    out = tmp_path / "grid.yaml"
    write_grid(out, payload)
    assert out.read_text(encoding="utf-8") == GRID_PATH.read_text(encoding="utf-8")


def test_status_update_does_not_change_trial_values(tmp_path):
    payload = load_grid(GRID_PATH)
    payload["trials"][0]["status"] = "completed"
    out = tmp_path / "grid.yaml"
    write_grid(out, payload)
    assert [_row(trial) for trial in load_grid(out)["trials"]] == EXPECTED_TRIALS
