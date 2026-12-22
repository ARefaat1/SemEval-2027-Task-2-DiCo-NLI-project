"""Exact recorded blending math for ens_cv5_slsqp_check (no torch required)."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy.special import softmax

from deploy.common.config import (
    LABELS,
    SHARD_META,
    SHARD_ORDER,
    SYMMETRIC_B_EQ,
    SYMMETRIC_B_NEG,
    TAGTREE_ACTIONS,
)


def blend_shard_logits(
    shard_logits: Mapping[str, Sequence[float]],
) -> dict[str, object]:
    """Blend 4-class logits from the 3 shards using exact recorded calibration.

    Formula mirrors ``models/ensemble.py`` with ``mode="probs"``:
      1. Temperature-scale each shard's 5-fold mean logits: ``p_i = softmax(z_i / T_i)``
      2. Weighted probability average: ``p = sum_i w_i * p_i`` (normalized weights)
      3. Log-probabilities + directionally-symmetric class offsets ``[b_eq, 0, 0, b_neg]``
      4. Final decision is ``argmax`` of the bias-adjusted scores; normalized
         probabilities are returned via ``softmax`` of the adjusted scores.
    """
    missing = [s for s in SHARD_ORDER if s not in shard_logits]
    if missing:
        raise ValueError(f"Missing shard logits: {missing}")

    weights = np.array([float(SHARD_META[s]["weight"]) for s in SHARD_ORDER], dtype=np.float64)
    weights = weights / weights.sum()
    temps = [float(SHARD_META[s]["temperature"]) for s in SHARD_ORDER]

    probs = np.zeros(len(LABELS), dtype=np.float64)
    for w, shard_key, temp in zip(weights, SHARD_ORDER, temps):
        z = np.asarray(shard_logits[shard_key], dtype=np.float64)
        if z.shape != (len(LABELS),):
            raise ValueError(f"Shard '{shard_key}' returned invalid logit shape {z.shape}")
        if not np.all(np.isfinite(z)):
            raise ValueError(f"Shard '{shard_key}' returned non-finite logits")
        probs += w * softmax(z / max(temp, 1e-4))

    log_probs = np.log(np.clip(probs, 1e-9, 1.0))
    bias = np.array([SYMMETRIC_B_EQ, 0.0, 0.0, SYMMETRIC_B_NEG], dtype=np.float64)
    adjusted = log_probs + bias

    pred_idx = int(np.argmax(adjusted))
    label = LABELS[pred_idx]
    final_probs = softmax(adjusted)

    return {
        "label": label,
        "confidence": float(final_probs[pred_idx]),
        "probabilities": {lbl: round(float(p), 6) for lbl, p in zip(LABELS, final_probs)},
        "tag_action": TAGTREE_ACTIONS[label]["action"],
        "action_summary": TAGTREE_ACTIONS[label]["summary"],
    }
