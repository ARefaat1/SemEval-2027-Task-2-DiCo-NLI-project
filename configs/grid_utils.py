"""Helpers for the pre-registered Track 1 method-C grid search."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

GRID_HEADER = (
    "# Pre-registered grid, track 1, method C, dev only. "
    "Selection is on dev weighted F1. Written before any run.\n"
)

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


def encode_lam(value: Any) -> str:
    return str(float(value)).replace(".", "p")


def encode_lr(value: Any) -> str:
    text = f"{float(value):g}"
    if "e" in text.lower():
        mantissa, exponent = text.lower().split("e")
        return f"{mantissa.replace('.', 'p')}e{abs(int(exponent))}"
    return text.replace(".", "p")


def make_run_name(entry: Mapping[str, Any]) -> str:
    return (
        f"{entry['method']}-{entry['backbone_code']}-t{entry['track']}"
        f"-s{entry['seed']}-lam{encode_lam(entry['lam'])}"
        f"-lr{encode_lr(entry['lr'])}-e{entry['epochs']}"
        f"-b{entry['batch_size']}-{entry['trial_id']}"
    )


def canonical_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: entry[key]
        for key in sorted(entry)
        if key not in {"status", "config_hash"}
    }


def config_hash(entry: Mapping[str, Any]) -> str:
    payload = json.dumps(
        canonical_entry(entry),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:6]


def load_grid(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict) or "trials" not in payload:
        raise ValueError(f"Grid file has no 'trials' list: {path}")
    return payload


def write_grid(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(GRID_HEADER)
        yaml.safe_dump(
            dict(payload),
            handle,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )


def run_dir(runs_root: Path, entry: Mapping[str, Any]) -> Path:
    return Path(runs_root) / make_run_name(entry)


def scores_txt(runs_root: Path, entry: Mapping[str, Any]) -> Path:
    return run_dir(runs_root, entry) / "scores" / "scores.txt"


def has_scores(runs_root: Path, entry: Mapping[str, Any]) -> bool:
    return scores_txt(runs_root, entry).is_file()


def read_wall_clock(runs_root: Path, entry: Mapping[str, Any]) -> float | None:
    path = run_dir(runs_root, entry) / "config.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    value = payload.get("wall_clock_seconds")
    return float(value) if value is not None else None


def write_trial_config(
    runs_root: Path,
    entry: Mapping[str, Any],
    status: str,
    elapsed_seconds: float,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    out_dir = run_dir(runs_root, entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "config.json"
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    payload.update(
        {
            "trial_id": entry["trial_id"],
            "run_name": make_run_name(entry),
            "config_hash": entry["config_hash"],
            "status": status,
            "wall_clock_seconds": round(elapsed_seconds, 2),
        }
    )
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def log_has_run(log_path: Path, run_name: str) -> bool:
    log_path = Path(log_path)
    if not log_path.is_file() or log_path.stat().st_size == 0:
        return False
    with log_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("run_name") == run_name:
                return True
    return False


def append_log_row(
    log_path: Path,
    runs_root: Path,
    entry: Mapping[str, Any],
    metrics: Mapping[str, float],
) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.is_file() and log_path.stat().st_size > 0
    if exists:
        with log_path.open("r", newline="", encoding="utf-8") as handle:
            fieldnames = csv.DictReader(handle).fieldnames or LOG_COLUMNS
    else:
        fieldnames = LOG_COLUMNS

    out_dir = run_dir(runs_root, entry)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": make_run_name(entry),
        "track": entry["track"],
        "method": entry["method"],
        "backbone": entry["model"],
        "seed": entry["seed"],
        "lam": entry["lam"],
        "lr": entry["lr"],
        "epochs": entry["epochs"],
        "batch_size": entry["batch_size"],
        "max_length": entry.get("max_length", 128),
        "dev_weighted_f1": metrics["weighted_f1"],
        "dev_soft_cons": metrics["soft_cons"],
        "dev_hard_cons": metrics["hard_cons"],
        "dev_macro_f1": metrics["macro_f1"],
        "dev_accuracy": metrics["accuracy"],
        "config_path": str(out_dir / "config.json"),
        "predictions_path": str(out_dir / "dev_predictions.csv"),
    }
    if "is_smoke" in fieldnames:
        row["is_smoke"] = "no"

    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_scores(runs_root: Path, entry: Mapping[str, Any]) -> dict[str, float]:
    path = run_dir(runs_root, entry) / "scores" / "scores.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    classification = payload["classification"]
    consistency = payload["consistency"]
    return {
        "weighted_f1": classification["weighted_f1"],
        "macro_f1": classification["macro_f1"],
        "accuracy": classification["accuracy"],
        "soft_cons": consistency["soft_cons"],
        "hard_cons": consistency["hard_cons"],
    }


def train_command(
    entry: Mapping[str, Any],
    *,
    python: str,
    project_root: Path,
    runs_root: Path,
    train_path: Path,
    dev_path: Path,
) -> list[str]:
    out_dir = run_dir(runs_root, entry)
    return [
        python,
        "-m",
        "configs.run_trial",
        "--method",
        str(entry["method"]),
        "--lam",
        str(entry["lam"]),
        "--lr",
        str(entry["lr"]),
        "--epochs",
        str(entry["epochs"]),
        "--batch_size",
        str(entry["batch_size"]),
        "--max_length",
        str(entry.get("max_length", 128)),
        "--warmup",
        str(entry.get("warmup", 0.1)),
        "--wd",
        str(entry.get("wd", 1e-5)),
        "--seed",
        str(entry["seed"]),
        "--model",
        str(entry["model"]),
        "--train",
        str(train_path),
        "--dev",
        str(dev_path),
        "--out_dir",
        str(out_dir),
    ]


def print_grid_table(runs_root: Path, trials: Sequence[Mapping[str, Any]]) -> None:
    print(f"{'trial_id':8} {'status':10} {'scores':8} run_name")
    for entry in trials:
        print(
            f"{entry['trial_id']:8} {str(entry.get('status', '')):10} "
            f"{str(has_scores(runs_root, entry)):8} {make_run_name(entry)}"
        )
