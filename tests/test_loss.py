"""Torch-only consistency-loss tests; skipped automatically without torch."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.config import REV_INDEX
from src.model import consistency_loss, reversed_probs


def test_consistency_loss_is_zero_when_mask_is_empty():
    logits_x = torch.randn(4, 4)
    logits_rev = torch.randn(4, 4)
    has_rev = torch.zeros(4)
    assert consistency_loss(logits_x, logits_rev, has_rev).item() == 0.0


def test_rev_applied_twice_is_identity():
    probs = torch.randn(5, 4)
    assert torch.allclose(reversed_probs(reversed_probs(probs)), probs)


def test_mean_reduction_uses_reversible_count_not_batch_size():
    logits_x = torch.tensor(
        [[10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]], dtype=torch.float32
    )
    logits_rev = torch.tensor(
        [[0.0, 10.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]], dtype=torch.float32
    )
    has_rev = torch.tensor([1.0, 0.0])
    value = consistency_loss(logits_x, logits_rev, has_rev)
    expected = ((torch.softmax(logits_x[0], -1) - torch.softmax(logits_rev[0], -1)[REV_INDEX]) ** 2).sum()
    assert value.item() == pytest.approx(expected.item())
