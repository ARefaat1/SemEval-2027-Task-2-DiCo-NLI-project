"""Torch-only final-epoch reporting test; skipped automatically without torch."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import src.data as data_module
import src.train as train_module
from src.naming import make_run_name
from src.train import TrainingSettings, run_training


class FakeTokenizer:
    """Tiny tokenizer with the two methods used by the training code."""

    pad_token_id = 0

    def __call__(self, text1, text2, **kwargs):
        del text2, kwargs
        ids = []
        for index, _ in enumerate(text1):
            ids.append([1 + index % 3, 2, 3] if index % 2 else [1 + index % 3, 2])
        return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}

    def pad(self, features, **kwargs):
        del kwargs
        width = max(len(item["input_ids"]) for item in features)
        input_ids, attention = [], []
        for item in features:
            pad = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [0] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


class TinyModel(torch.nn.Module):
    """Random-init model that records dev predictions and evaluation calls."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 8)
        self.classifier = torch.nn.Linear(8, 4)
        self.eval_calls = 0
        self.last_eval_predictions = None

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        del attention_mask, kwargs
        hidden = self.embedding(input_ids).mean(dim=1)
        logits = self.classifier(hidden)
        if not self.training:
            self.eval_calls += 1
            self.last_eval_predictions = logits.argmax(dim=-1).tolist()
        loss = (
            torch.nn.functional.cross_entropy(logits, labels)
            if labels is not None
            else logits.sum() * 0.0
        )
        return SimpleNamespace(loss=loss, logits=logits)


def _fake_frame() -> pd.DataFrame:
    rows = [
        ("d1", "p1", "FORWARD_ENTAILMENT", "d2"),
        ("d2", "p1", "BACKWARD_ENTAILMENT", "d1"),
        ("d3", "p2", "EQUIVALENCE", "d4"),
        ("d4", "p2", "EQUIVALENCE", "d3"),
        ("d5", "p3", "BACKWARD_ENTAILMENT", "d6"),
        ("d6", "p3", "FORWARD_ENTAILMENT", "d5"),
        ("d7", "p4", "NEGATIVE_OTHER", ""),
        ("d8", "p5", "NEGATIVE_OTHER", ""),
    ]
    return pd.DataFrame(rows, columns=["instance_id", "pair_id", "label", "reverse_pair_id"]).assign(
        text1="a", text2="b"
    )


def test_final_epoch_predictions_and_config(tmp_path, monkeypatch):
    frame = _fake_frame()
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    frame.to_csv(dev_dir / "dico_nli_dev_track1_reference.csv", index=False)

    monkeypatch.setattr(data_module, "TRACK_DIR", tmp_path)
    monkeypatch.setattr(train_module, "RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(train_module, "load_split", lambda track, split: frame.copy())

    model = TinyModel()
    settings = TrainingSettings(
        method="C",
        lam=1.0,
        lr=1e-3,
        epochs=2,
        batch_size=4,
        seed=42,
        model="tiny",
        track=1,
        trial="TINY",
        max_length=16,
    )
    run_training(
        settings,
        model_factory=lambda name: model,
        tokenizer_factory=lambda name: FakeTokenizer(),
    )

    out_dir = tmp_path / make_run_name(settings.entry())
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    status = json.loads((out_dir / "run_status.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(out_dir / "dev_predictions.csv", dtype=str)

    labels = [
        "EQUIVALENCE",
        "FORWARD_ENTAILMENT",
        "BACKWARD_ENTAILMENT",
        "NEGATIVE_OTHER",
    ]
    assert config["reporting_rule"] == "final_epoch"
    assert status["status"] == "completed"
    assert model.eval_calls == 1
    assert predictions["label"].tolist() == [
        labels[index] for index in model.last_eval_predictions
    ]
