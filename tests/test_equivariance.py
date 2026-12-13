"""Tests for Z_2 directional equivariance and NLI label detection."""

import pytest
import torch

from models.equivariant_nli import (
    REV_PERM,
    EquivariantDiCoHead,
    compute_symmetric_js_loss,
    detect_nli_label_order,
    masked_cls_mean_pool,
)


def test_detect_nli_label_order_variants():
    assert detect_nli_label_order({"entailment": 0, "neutral": 1, "contradiction": 2}) == (0, 1, 2)
    assert detect_nli_label_order({"CONTRADICTION": 0, "NEUTRAL": 1, "ENTAILMENT": 2}) == (2, 1, 0)
    assert detect_nli_label_order({"contradiction": 0, "entailment": 1, "neutral": 2}) == (1, 2, 0)
    assert detect_nli_label_order({"LABEL_0": 0, "LABEL_1": 1}) is None
    assert detect_nli_label_order(None) is None


@pytest.mark.parametrize("has_nli", [False, True])
def test_equivariant_head_exact_swap_symmetry(has_nli: bool):
    torch.manual_seed(7)
    head = EquivariantDiCoHead(repr_dim=16, has_nli_head=has_nli, hidden_dim=32, dropout=0.2, multi_sample_dropout=3)
    head.eval()

    h_ab = torch.randn(4, 16)
    h_ba = torch.randn(4, 16)
    nli_ab = torch.randn(4, 3) if has_nli else None
    nli_ba = torch.randn(4, 3) if has_nli else None

    out_fwd = head(h_ab, h_ba, nli_ab=nli_ab, nli_ba=nli_ba)
    out_rev = head(h_ba, h_ab, nli_ab=nli_ba, nli_ba=nli_ab)

    perm = torch.tensor(REV_PERM, dtype=torch.long)
    expected_rev_logits = out_fwd["logits"][:, perm]

    assert torch.allclose(out_rev["logits"], expected_rev_logits, atol=1e-6)
    assert torch.allclose(out_rev["ent_ab_logit"], out_fwd["ent_ba_logit"], atol=1e-6)
    assert torch.allclose(out_rev["ent_ba_logit"], out_fwd["ent_ab_logit"], atol=1e-6)


def test_equivariant_head_identical_inputs_zero_asymmetry():
    torch.manual_seed(11)
    head = EquivariantDiCoHead(repr_dim=12, has_nli_head=True, hidden_dim=24)
    head.eval()

    h = torch.randn(3, 12)
    nli = torch.randn(3, 3)
    out = head(h, h, nli_ab=nli, nli_ba=nli)

    # When A == B, FORWARD_ENTAILMENT (idx 1) and BACKWARD_ENTAILMENT (idx 2) must match.
    assert torch.allclose(out["logits"][:, 1], out["logits"][:, 2], atol=1e-6)
    assert torch.allclose(out["ent_ab_logit"], out["ent_ba_logit"], atol=1e-6)


def test_masked_cls_mean_pool_ignores_padding():
    hidden = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]],
        [[2.0, 0.0], [4.0, 2.0], [6.0, 4.0]],
    ])
    mask = torch.tensor([
        [1, 1, 0],
        [1, 1, 1],
    ])
    pooled = masked_cls_mean_pool(hidden, mask)
    assert pooled.shape == (2, 4)
    assert torch.allclose(pooled[0], torch.tensor([1.0, 2.0, 2.0, 3.0]))
    assert torch.allclose(pooled[1], torch.tensor([2.0, 0.0, 4.0, 2.0]))


def test_symmetric_js_loss_is_zero_when_identical():
    logits = torch.tensor([[1.0, -2.0, 0.5, 0.0]])
    assert compute_symmetric_js_loss(logits, logits).item() == pytest.approx(0.0, abs=1e-6)
