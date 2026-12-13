"""Tests for train_diconli helpers and ensemble symmetry."""

import numpy as np
import pandas as pd
import torch

from models.ensemble import apply_symmetric_bias, blend_logits
from models.equivariant_nli import REV_PERM
from models.train_diconli import (
    augment_negative_reverse,
    build_unique_pair_records,
    compute_consistency_penalty,
    infer_pair_groups,
)


def test_augment_negative_reverse_adds_reversed_negatives():
    df = pd.DataFrame(
        {
            "instance_id": ["p1_a", "p1_b", "p2_a"],
            "pair_id": ["p1", "p1", "p2"],
            "reverse_pair_id": ["p1_b", "p1_a", ""],
            "text1": ["a brown dog", "a dog", "off Mexico"],
            "text2": ["a dog", "a brown dog", "on Mexico"],
            "label": ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"],
        }
    )
    aug = augment_negative_reverse(df)
    assert len(aug) == 4
    neg_rows = aug[aug["label"] == "NEGATIVE_OTHER"]
    assert len(neg_rows) == 2
    assert set(neg_rows["text1"]) == {"off Mexico", "on Mexico"}
    assert neg_rows.iloc[0]["reverse_pair_id"] == neg_rows.iloc[1]["instance_id"]
    assert neg_rows.iloc[1]["reverse_pair_id"] == neg_rows.iloc[0]["instance_id"]


def test_build_unique_pair_records_weights():
    df = pd.DataFrame(
        {
            "instance_id": ["p1_a", "p1_b", "p2_a"],
            "reverse_pair_id": ["p1_b", "p1_a", ""],
            "text1": ["a brown dog", "a dog", "off Mexico"],
            "text2": ["a dog", "a brown dog", "on Mexico"],
            "label": ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"],
        }
    )
    uniq = build_unique_pair_records(df, neg_weight=1.5)
    assert len(uniq) == 2
    assert uniq.iloc[0]["weight"] == 2.0
    assert uniq.iloc[1]["weight"] == 1.5


def test_infer_pair_groups_keeps_pairs_together():
    df = pd.DataFrame(
        {
            "instance_id": ["1", "2", "3"],
            "pair_id": ["p1", "p1", "p2"],
            "text1": ["a", "b", "c"],
            "text2": ["b", "a", "d"],
        }
    )
    groups = infer_pair_groups(df)
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_consistency_penalty_modes():
    logits = torch.tensor([[0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0]])
    pairs = torch.tensor([[0, 1]], dtype=torch.long)
    assert compute_consistency_penalty(logits, pairs, "js").item() == 0.0
    assert compute_consistency_penalty(logits, pairs, "logit_mse").item() == 0.0
    assert compute_consistency_penalty(logits, pairs, "mse").item() == 0.0

    bad = torch.tensor([[0.0, 4.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
    assert compute_consistency_penalty(bad, pairs, "js").item() > 0.0


def test_ensemble_preserves_directional_symmetry():
    z_fwd = np.array([[1.0, 3.0, -1.0, -2.0]])
    z_rev = z_fwd[:, REV_PERM]
    b_fwd = apply_symmetric_bias(blend_logits([z_fwd], [1.0]), b_eq=0.2, b_neg=-0.3)
    b_rev = apply_symmetric_bias(blend_logits([z_rev], [1.0]), b_eq=0.2, b_neg=-0.3)
    assert np.allclose(b_rev, b_fwd[:, REV_PERM])
