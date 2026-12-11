"""Regression tests for final-epoch-only dev reporting."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import models.train_deberta as train_deberta
from evaluation_functions.scorer import score_files
from models.train_deberta import fit_and_report, write_predictions


class TinyTrainModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(len(train_deberta.LABELS)))

    def forward(self, input_ids=None, labels=None, **kwargs):
        batch_size = labels.shape[0] if labels is not None else input_ids.shape[0]
        logits = self.logits.unsqueeze(0).repeat(batch_size, 1)
        if labels is None:
            loss = logits.sum() * 0.0
        else:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return SimpleNamespace(loss=loss, logits=logits)


def make_dev_files(tmp_path):
    reference = pd.DataFrame(
        [
            {
                "instance_id": "d1",
                "pair_id": "p1",
                "reverse_pair_id": "d2",
                "label": "FORWARD_ENTAILMENT",
            },
            {
                "instance_id": "d2",
                "pair_id": "p1",
                "reverse_pair_id": "d1",
                "label": "BACKWARD_ENTAILMENT",
            },
            {
                "instance_id": "d3",
                "pair_id": "p2",
                "reverse_pair_id": "d4",
                "label": "EQUIVALENCE",
            },
            {
                "instance_id": "d4",
                "pair_id": "p2",
                "reverse_pair_id": "d3",
                "label": "EQUIVALENCE",
            },
        ]
    )
    dev_path = tmp_path / "dev_reference.csv"
    reference.to_csv(dev_path, index=False)
    return reference, dev_path


def make_train_batch(label_ids):
    return {
        "model_inputs": {
            "input_ids": torch.zeros((len(label_ids), 2), dtype=torch.long),
            "attention_mask": torch.ones((len(label_ids), 2), dtype=torch.long),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        },
        "pair_indices": torch.empty((0, 2), dtype=torch.long),
    }


def make_dev_batch(count):
    return {
        "input_ids": torch.zeros((count, 2), dtype=torch.long),
        "attention_mask": torch.ones((count, 2), dtype=torch.long),
    }


def test_two_epochs_score_only_final_epoch_predictions(tmp_path, monkeypatch):
    reference, dev_path = make_dev_files(tmp_path)
    dev_df = reference[["instance_id"]]
    model = TinyTrainModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    train_loader = [make_train_batch([0, 1, 0, 0])]
    dev_loader = [make_dev_batch(len(reference))]

    epoch_predictions = [
        [
            "FORWARD_ENTAILMENT",
            "BACKWARD_ENTAILMENT",
            "EQUIVALENCE",
            "EQUIVALENCE",
        ],
        [
            "FORWARD_ENTAILMENT",
            "FORWARD_ENTAILMENT",
            "EQUIVALENCE",
            "NEGATIVE_OTHER",
        ],
    ]
    calls = []

    def fake_predict_logits(model, loader, device):
        labels = epoch_predictions[len(calls)]
        calls.append(labels)
        logits = torch.full((len(labels), len(train_deberta.LABELS)), -10.0)
        for row, label in enumerate(labels):
            logits[row, train_deberta.LABEL2ID[label]] = 10.0
        return logits

    monkeypatch.setattr(train_deberta, "predict_logits", fake_predict_logits)

    out_dir = tmp_path / "run"
    final_metrics = fit_and_report(
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        epochs=2,
        effective_lam=0.0,
        dev_df=dev_df,
        dev_path=dev_path,
        out_dir=out_dir,
        save_model=False,
    )

    assert len(calls) == 2
    assert (out_dir / "epoch_diagnostics.csv").is_file()

    final_frame = pd.read_csv(
        out_dir / "final_epoch_dev_predictions.csv", dtype=str
    )
    alias_frame = pd.read_csv(out_dir / "dev_predictions.csv", dtype=str)
    assert final_frame["label"].tolist() == epoch_predictions[-1]
    assert alias_frame["label"].tolist() == epoch_predictions[-1]

    scored_payload = json.loads(
        (out_dir / "scores" / "scores.json").read_text(encoding="utf-8")
    )
    expected = score_files(
        dev_path,
        out_dir / "final_epoch_dev_predictions.csv",
        output_dir=None,
        write_outputs=False,
    )
    assert scored_payload["classification"]["weighted_f1"] == pytest.approx(
        expected.weighted_f1
    )
    assert scored_payload["consistency"]["hard_cons"] == pytest.approx(
        expected.hard_cons
    )
    assert final_metrics["weighted_f1"] == pytest.approx(expected.weighted_f1)

    first_path = tmp_path / "epoch1_predictions.csv"
    write_predictions(first_path, dev_df["instance_id"], epoch_predictions[0])
    first = score_files(
        dev_path,
        first_path,
        output_dir=None,
        write_outputs=False,
    )
    assert first.weighted_f1 == pytest.approx(1.0)
    assert expected.weighted_f1 < 1.0
    assert expected.weighted_f1 != pytest.approx(first.weighted_f1)
