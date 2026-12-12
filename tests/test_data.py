"""Local data-loading and reversal-link tests for Track 1."""

from __future__ import annotations

import pytest

from src.config import TRACK_DIR
from src.data import check_reversal_links, load_split

DEV_PATH = TRACK_DIR / "dev" / "dico_nli_dev_track1_reference.csv"
TRAIN_PATH = TRACK_DIR / "train" / "dico_nli_train_track1_reference.csv"


def test_track1_dev_shape_and_reciprocity():
    if not DEV_PATH.is_file():
        pytest.skip(f"Track 1 dev reference is missing: {DEV_PATH}")
    frame = load_split(track=1, split="dev")
    assert list(frame.columns) == [
        "instance_id",
        "text1",
        "text2",
        "label",
        "reverse_pair_id",
    ]
    assert len(frame) == 660
    check_reversal_links(frame)


def test_track1_train_links_are_reciprocal():
    if not TRAIN_PATH.is_file():
        pytest.skip(f"Track 1 train reference is missing: {TRAIN_PATH}")
    check_reversal_links(load_split(track=1, split="train"))


def test_other_tracks_are_not_implemented():
    with pytest.raises(NotImplementedError):
        load_split(track=2, split="dev")


def test_missing_file_names_the_path(monkeypatch, tmp_path):
    import src.data as data_module

    monkeypatch.setattr(data_module, "TRACK_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="Data file not found"):
        load_split(track=1, split="dev")
