"""Torch/transformers model helpers.  Imported only in Colab training code."""

from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import LABELS, REV_INDEX


def build_tokenizer(model_name: str):
    """Load a tokenizer and reject tokenizers known to be incompatible here."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    class_name = type(tokenizer).__name__
    if "Tiktoken" in class_name or "GPT" in class_name:
        raise RuntimeError(
            f"Refusing tokenizer {class_name!r}; this project needs a "
            "sentencepiece-based multilingual tokenizer."
        )
    return tokenizer


def build_model(model_name: str):
    """Load a four-label sequence-classification model."""
    label2id = {label: index for index, label in enumerate(LABELS)}
    id2label = {index: label for label, index in label2id.items()}
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )


def reversed_probs(probs: torch.Tensor) -> torch.Tensor:
    """Return probabilities with the label axis reversed."""
    return probs[:, REV_INDEX]


def consistency_loss(
    logits_x: torch.Tensor,
    logits_rev: torch.Tensor,
    has_rev: torch.Tensor,
) -> torch.Tensor:
    """Mean squared distance between p(x) and Rev(p(x_rev)) over pairs.

    This is the same formula as the legacy ``compute_consistency_loss``:
    softmax on the forward logits, softmax on the reversed logits with
    ``REV_INDEX`` applied, squared L2 distance per item.  The mask and
    denominator are the only structural difference; with an all-ones mask the
    result is line-for-line equivalent to the old mean over pair indices.
    """
    probs_x = torch.softmax(logits_x.float(), dim=-1)
    probs_rev = torch.softmax(logits_rev.float(), dim=-1)[:, REV_INDEX]
    per_item = ((probs_x - probs_rev) ** 2).sum(dim=-1)

    mask = has_rev.to(device=per_item.device, dtype=per_item.dtype)
    denominator = mask.sum().clamp(min=1)
    return (per_item * mask).sum() / denominator


def assert_consistency_mask(has_rev: torch.Tensor, lam: float) -> None:
    """Assert a non-empty reverse mask when the consistency term is active."""
    if lam > 0:
        assert has_rev.sum().item() > 0, (
            "lam > 0 requires at least one reversible item in the batch."
        )
