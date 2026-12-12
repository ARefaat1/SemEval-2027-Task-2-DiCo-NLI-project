"""Track 1 data loading and reciprocity checks.

Only Track 1 is implemented.  Other tracks raise ``NotImplementedError``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from .config import TRACK_DIR

OUTPUT_COLUMNS = ["instance_id", "text1", "text2", "label", "reverse_pair_id"]
_REQUIRED_COLUMNS = ("instance_id", "label")


def split_path(track: Union[int, str], split: str) -> Path:
    """Return the fixed reference CSV path for one Track 1 split."""
    if str(track) != "1":
        raise NotImplementedError("Only Track 1 is supported.")
    if split not in ("train", "dev"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'dev'.")
    return TRACK_DIR / split / f"dico_nli_{split}_track1_reference.csv"


def load_split(
    track: Union[int, str] = 1,
    split: str = "train",
) -> pd.DataFrame:
    """Load a Track 1 reference split with the five modelling columns.

    Missing text columns or values are filled with an empty string.  The
    instance id and label columns are required and produce a clear error when
    absent.  Track 1 is the only supported track.
    """
    path = split_path(track, split)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in _REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {path}")

    for column in ("text1", "text2", "reverse_pair_id"):
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)

    for column in ("instance_id", "label"):
        frame[column] = frame[column].fillna("").astype(str)

    return frame[OUTPUT_COLUMNS].copy()


def check_reversal_links(df: pd.DataFrame) -> None:
    """Raise if any non-empty reverse_pair_id is missing or not reciprocal."""
    if "instance_id" not in df.columns or "reverse_pair_id" not in df.columns:
        raise ValueError("DataFrame must contain instance_id and reverse_pair_id.")

    ids = df["instance_id"].astype(str)
    if ids.duplicated().any():
        duplicates = ids[ids.duplicated()].head(5).tolist()
        raise ValueError(f"Duplicate instance_id values: {duplicates}")

    by_id = dict(zip(ids, df["reverse_pair_id"].astype(str)))
    bad: list[str] = []
    for instance_id, reverse_id in zip(ids, df["reverse_pair_id"].astype(str)):
        reverse_id = reverse_id.strip()
        if not reverse_id:
            continue
        if reverse_id not in by_id:
            bad.append(f"{instance_id} -> {reverse_id} (missing)")
        elif by_id[reverse_id].strip() != instance_id:
            bad.append(
                f"{instance_id} -> {reverse_id} (points back to {by_id[reverse_id]!r})"
            )
        if len(bad) == 5:
            break

    if bad:
        raise ValueError(
            "Invalid reverse_pair_id links (first 5): " + "; ".join(bad)
        )
