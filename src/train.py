"""Track 1 DeBERTa training.  Torch is imported only in this Colab module."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorWithPadding, __version__ as transformers_version
from transformers import get_linear_schedule_with_warmup

from .config import DEFAULTS, LABELS, RESULTS_ROOT
from .data import check_reversal_links, load_split, split_path
from .model import assert_consistency_mask, build_model, build_tokenizer, consistency_loss
from .naming import config_hash, make_run_name
from .results_log import append_row, read_header
from .scoring import read_scores, score_predictions
from .seeds import set_all_seeds

LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for index, label in enumerate(LABELS)}


@dataclass
class TrainingSettings:
    """One reproducible training configuration."""

    method: str = "C"
    lam: float = DEFAULTS["lam"]
    lr: float = DEFAULTS["lr"]
    epochs: int = DEFAULTS["epochs"]
    batch_size: int = DEFAULTS["batch_size"]
    seed: int = DEFAULTS["seed"]
    model: str = "microsoft/mdeberta-v3-base"
    track: int = 1
    trial: str = "manual"
    limit_rows: int | None = None
    amp: bool = DEFAULTS["amp"]
    save_model: bool = DEFAULTS["save_model"]
    max_length: int = DEFAULTS["max_length"]
    warmup: float = DEFAULTS["warmup"]
    weight_decay: float = DEFAULTS["weight_decay"]

    def __post_init__(self) -> None:
        """Reject unsupported methods, tracks, and sizes early."""
        if self.method not in ("A", "B", "C"):
            raise ValueError(f"Unknown method: {self.method}")
        if self.track != 1:
            raise NotImplementedError("Only Track 1 is supported.")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")
        if self.limit_rows is not None and self.limit_rows < 1:
            raise ValueError("limit_rows must be positive when provided.")

    def entry(self) -> dict[str, Any]:
        """Return the fields used by naming, hashing, and logging."""
        lam = 0.0 if self.method in ("A", "B") else self.lam
        return {
            "method": self.method,
            "backbone": self.model,
            "track": self.track,
            "seed": self.seed,
            "lam": lam,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "warmup": self.warmup,
            "weight_decay": self.weight_decay,
            "trial": self.trial,
            "limit_rows": self.limit_rows,
        }


class GroupedDataset(Dataset):
    """Dataset whose items are one row or one reciprocal pair of rows."""

    def __init__(self, groups, encodings, labels) -> None:
        self.groups = groups
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict:
        group = self.groups[index]

        def item(row_index):
            return {
                key: values[row_index] for key, values in self.encodings.items()
            } | {"labels": self.labels[row_index]}

        return {
            "x": item(group["x"]),
            "x_rev": item(group["x_rev"]) if group["x_rev"] is not None else None,
        }


class EvalDataset(Dataset):
    """Flat tokenized dataset used for dev inference."""

    def __init__(self, encodings) -> None:
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict:
        return {key: values[index] for key, values in self.encodings.items()}


class GroupedCollator:
    """Flatten grouped items and keep the pair row indices."""

    def __init__(self, tokenizer) -> None:
        self.base = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, batch: list[dict]) -> dict:
        flat: list[dict] = []
        pairs: list[tuple[int, int]] = []
        for group in batch:
            flat.append(group["x"])
            if group["x_rev"] is not None:
                pairs.append((len(flat) - 1, len(flat)))
                flat.append(group["x_rev"])
        model_inputs = self.base(flat)
        pair_indices = (
            torch.tensor(pairs, dtype=torch.long)
            if pairs
            else torch.empty((0, 2), dtype=torch.long)
        )
        return {"model_inputs": model_inputs, "pair_indices": pair_indices}


class RunLogger:
    """Write every training line to both the console and train_log.txt."""

    def __init__(self, path: Path) -> None:
        self.handle = path.open("w", encoding="utf-8")

    def __call__(self, message: str) -> None:
        print(message)
        self.handle.write(message + "\n")
        self.handle.flush()

    def close(self) -> None:
        """Close the log file."""
        self.handle.close()


def _build_groups(frame: pd.DataFrame, method: str) -> tuple[list[dict], int]:
    """Group reciprocal pairs so both directions stay in one batch."""
    id_to_index = {
        instance_id: index
        for index, instance_id in enumerate(frame["instance_id"].tolist())
    }
    visited: set[int] = set()
    groups: list[dict] = []
    pair_count = 0

    for index in range(len(frame)):
        if index in visited:
            continue
        reverse_id = str(frame.iloc[index]["reverse_pair_id"]).strip()
        reverse_index = id_to_index.get(reverse_id) if reverse_id else None
        paired = (
            reverse_index is not None
            and reverse_index != index
            and reverse_index not in visited
        )
        if paired:
            visited.update((index, reverse_index))
            pair_count += 1
            groups.append(
                {"x": index, "x_rev": None if method == "A" else reverse_index}
            )
        else:
            visited.add(index)
            groups.append({"x": index, "x_rev": None})
    return groups, pair_count


def _limited(frame: pd.DataFrame, limit_rows: int | None) -> pd.DataFrame:
    """Take a smoke subset and blank links that point outside it."""
    if limit_rows is None:
        return frame
    subset = frame.head(limit_rows).copy()
    valid_ids = set(subset["instance_id"])
    subset["reverse_pair_id"] = subset["reverse_pair_id"].where(
        subset["reverse_pair_id"].isin(valid_ids), ""
    )
    return subset


def _load_data(settings: TrainingSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate train/dev data for the requested method."""
    train = _limited(load_split(settings.track, "train"), settings.limit_rows)
    dev = load_split(settings.track, "dev")

    unknown_train = sorted(set(train["label"]) - set(LABELS))
    unknown_dev = sorted(set(dev["label"]) - set(LABELS))
    if unknown_train or unknown_dev:
        raise ValueError(f"Unknown labels: train={unknown_train} dev={unknown_dev}")

    if settings.method in ("B", "C"):
        check_reversal_links(train)
        check_reversal_links(dev)
        if not train["reverse_pair_id"].astype(str).str.strip().ne("").any():
            raise ValueError("Methods B/C require at least one reverse_pair_id.")
    return train, dev


def _make_loaders(
    settings: TrainingSettings, tokenizer, train, dev
) -> tuple[DataLoader, DataLoader, int]:
    """Encode texts and return grouped train/dev loaders plus pair count."""
    train_enc = tokenizer(
        train["text1"].tolist(),
        train["text2"].tolist(),
        truncation=True,
        max_length=settings.max_length,
        padding=False,
    )
    dev_enc = tokenizer(
        dev["text1"].tolist(),
        dev["text2"].tolist(),
        truncation=True,
        max_length=settings.max_length,
        padding=False,
    )
    labels = [LABEL2ID[label] for label in train["label"].tolist()]
    groups, pair_count = _build_groups(train, settings.method)

    generator = torch.Generator()
    generator.manual_seed(settings.seed)
    train_loader = DataLoader(
        GroupedDataset(groups, train_enc, labels),
        batch_size=settings.batch_size,
        shuffle=True,
        collate_fn=GroupedCollator(tokenizer),
        generator=generator,
    )
    dev_loader = DataLoader(
        EvalDataset(dev_enc),
        batch_size=settings.batch_size * 2,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    return train_loader, dev_loader, pair_count


def _train_epoch(model, loader, optimizer, scheduler, scaler, device, settings, lam):
    """Train one epoch and return its mean loss."""
    model.train()
    total_loss = 0.0
    batches = 0
    use_amp = scaler is not None
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        inputs = {key: value.to(device) for key, value in batch["model_inputs"].items()}
        pairs = batch["pair_indices"].to(device)

        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(**inputs)
            loss = outputs.loss
            if settings.method == "C" and lam > 0 and pairs.numel() > 0:
                x_logits = outputs.logits[pairs[:, 0]]
                rev_logits = outputs.logits[pairs[:, 1]]
                has_rev = torch.ones(x_logits.size(0), device=device)
                assert_consistency_mask(has_rev, lam)
                loss = loss + lam * consistency_loss(x_logits, rev_logits, has_rev)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite training loss.")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        total_loss += float(loss.item())
        batches += 1
    return total_loss / max(1, batches)


def _train_all(model, loader, settings, lam, device, log):
    """Run all epochs, logging one mean-loss line per epoch."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    total_steps = max(1, len(loader) * settings.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(settings.warmup * total_steps),
        num_training_steps=total_steps,
    )
    scaler = None
    if settings.amp:
        if not torch.cuda.is_available():
            raise RuntimeError("AMP was requested but CUDA is not available.")
        scaler = torch.amp.GradScaler("cuda", enabled=True)

    final_loss = 0.0
    for epoch in range(1, settings.epochs + 1):
        final_loss = _train_epoch(
            model, loader, optimizer, scheduler, scaler, device, settings, lam
        )
        log(f"Epoch {epoch}/{settings.epochs}: mean_loss={final_loss:.6f}")
    return final_loss


@torch.no_grad()
def _predict_labels(model, loader, device) -> list[str]:
    """Return dev labels in loader order."""
    model.eval()
    predicted: list[str] = []
    for batch in loader:
        inputs = {key: value.to(device) for key, value in batch.items()}
        logits = model(**inputs).logits.float()
        predicted.extend(int(index) for index in logits.argmax(dim=-1).tolist())
    return [ID2LABEL[index] for index in predicted]


def _write_predictions(path: Path, instance_ids, labels, expected_ids=None) -> None:
    """Write instance_id,label and enforce the dev-id contract."""
    instance_ids = [str(value) for value in instance_ids]
    labels = [str(value) for value in labels]
    if len(instance_ids) != len(labels):
        raise ValueError("Prediction id/label length mismatch.")
    if len(set(instance_ids)) != len(instance_ids):
        raise ValueError("Duplicate instance_id in predictions.")
    if expected_ids is not None and instance_ids != [str(x) for x in expected_ids]:
        raise ValueError("Prediction ids differ from dev ids.")
    pd.DataFrame({"instance_id": instance_ids, "label": labels}).to_csv(
        path, index=False
    )


def _config_payload(settings: TrainingSettings, run_name: str, out_dir: Path) -> dict:
    """Build the pre-training config.json payload."""
    entry = settings.entry()
    return {
        "run_name": run_name,
        "config_hash": config_hash(entry),
        "reporting_rule": "final_epoch",
        "start_time": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "transformers_version": transformers_version,
        "device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        ),
        "out_dir": str(out_dir),
        "is_smoke": settings.limit_rows is not None,
        **entry,
    }


def _log_row(settings, run_name, out_dir, prediction_path, metrics):
    """Build the experiment-log row from the existing header."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "track": settings.track,
        "method": settings.method,
        "backbone": settings.model,
        "seed": settings.seed,
        "lam": 0.0 if settings.method in ("A", "B") else settings.lam,
        "lr": settings.lr,
        "epochs": settings.epochs,
        "batch_size": settings.batch_size,
        "max_length": settings.max_length,
        "dev_weighted_f1": metrics["weighted_f1"],
        "dev_soft_cons": metrics["soft_cons"],
        "dev_hard_cons": metrics["hard_cons"],
        "dev_macro_f1": metrics["macro_f1"],
        "dev_accuracy": metrics["accuracy"],
        "config_path": str(out_dir / "config.json"),
        "predictions_path": str(prediction_path),
        "is_smoke": "yes" if settings.limit_rows is not None else "no",
    }


def _append_result(settings, run_name, out_dir, prediction_path, metrics, log):
    """Append only after scores exist, respecting the existing log header."""
    log_path = RESULTS_ROOT / "experiment_log.csv"
    header = read_header(log_path)
    if settings.limit_rows is not None and "is_smoke" not in header:
        log("Smoke run not appended: experiment_log.csv has no is_smoke column.")
        return
    row = _log_row(settings, run_name, out_dir, prediction_path, metrics)
    append_row(log_path, {column: row.get(column, "") for column in header})


def _record_failure(out_dir: Path, started: float, exc: Exception) -> None:
    """Write failure status and the last 40 training-log lines."""
    payload = {
        "status": "failed",
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "error": f"{type(exc).__name__}: {exc}",
    }
    (out_dir / "run_status.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    log_path = out_dir / "train_log.txt"
    tail = (
        log_path.read_text(encoding="utf-8").splitlines()[-40:]
        if log_path.is_file()
        else []
    )
    (out_dir / "error.log").write_text("\n".join(tail) + "\n", encoding="utf-8")


def _prepare_training(settings, run_name, out_dir, logger, factories):
    """Write config and build data, tokenizer, model, and loaders."""
    payload = _config_payload(settings, run_name, out_dir)
    (out_dir / "config.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    logger(f"Run: {run_name}")
    logger(f"Config hash: {payload['config_hash']}")

    set_all_seeds(settings.seed)
    logger("Loading train/dev splits")
    train, dev = _load_data(settings)
    logger(f"Train rows: {len(train)}; dev rows: {len(dev)}")

    model_factory, tokenizer_factory = factories
    tokenizer = (
        tokenizer_factory(settings.model)
        if tokenizer_factory
        else build_tokenizer(settings.model)
    )
    model = (
        model_factory(settings.model) if model_factory else build_model(settings.model)
    )
    model.float()
    train_loader, dev_loader, pair_count = _make_loaders(
        settings, tokenizer, train, dev
    )
    logger(f"Training groups: {len(train_loader.dataset)}; pairs: {pair_count}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return dev, model, train_loader, dev_loader, device


def _finalize_training(
    settings, run_name, out_dir, logger, dev, model, dev_loader, device, final_loss, started
):
    """Predict dev once, score, write status, and append the log row."""
    if settings.save_model:
        torch.save(model.state_dict(), out_dir / "model.pt")
    labels = _predict_labels(model, dev_loader, device)
    predictions = out_dir / "dev_predictions.csv"
    _write_predictions(predictions, dev["instance_id"], labels, dev["instance_id"])
    logger(f"Wrote predictions: {predictions}")

    score_predictions(predictions, split_path(settings.track, "dev"), out_dir / "scores")
    metrics = read_scores(out_dir / "scores")
    status = {
        "status": "completed",
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "final_training_loss": final_loss,
    }
    (out_dir / "run_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    _append_result(settings, run_name, out_dir, predictions, metrics, logger)
    logger(f"Completed: weighted_f1={metrics['weighted_f1']:.4f}")


def run_training(
    settings: TrainingSettings,
    *,
    model_factory: Callable[[str], Any] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
) -> None:
    """Train one configuration and write final-epoch dev results.

    Tests may inject a tiny model and tokenizer with ``model_factory`` and
    ``tokenizer_factory``; both receive the model name and must return
    duck-typed replacements.  No download hook exists.
    """
    entry = settings.entry()
    run_name = make_run_name(entry)
    root = RESULTS_ROOT / "smoke" if settings.limit_rows else RESULTS_ROOT
    out_dir = root / run_name
    if (out_dir / "scores" / "scores.txt").is_file():
        print(f"skip {out_dir}")
        return
    if out_dir.exists():
        raise FileExistsError(
            f"Output folder exists without scores/scores.txt: {out_dir}. "
            "Inspect or move it before rerunning."
        )

    out_dir.mkdir(parents=True)
    logger = RunLogger(out_dir / "train_log.txt")
    started = time.monotonic()
    try:
        dev, model, train_loader, dev_loader, device = _prepare_training(
            settings, run_name, out_dir, logger, (model_factory, tokenizer_factory)
        )
        lam = 0.0 if settings.method in ("A", "B") else settings.lam
        final_loss = _train_all(model, train_loader, settings, lam, device, logger)
        _finalize_training(
            settings, run_name, out_dir, logger, dev, model, dev_loader, device,
            final_loss, started,
        )
    except Exception as exc:
        _record_failure(out_dir, started, exc)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    from src.cli import main

    raise SystemExit(main())
