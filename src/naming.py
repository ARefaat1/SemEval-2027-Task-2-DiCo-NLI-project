"""Run-name and configuration-hash helpers.

For methods A and B the consistency weight is not used, so the name always
contains ``lam0`` and any supplied ``lam`` value is ignored.  This prevents two
otherwise identical A/B runs from receiving different folder names.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from .config import MODEL_SHORT

_EXCLUDED_HASH_FIELDS = {"status", "config_hash"}


def encode_lam(value: Any) -> str:
    """Encode a consistency weight without a decimal point."""
    return str(float(value)).replace(".", "p")


def encode_lr(value: Any) -> str:
    """Encode a learning rate without a decimal point or sign in the exponent."""
    text = f"{float(value):g}"
    if "e" in text.lower():
        mantissa, exponent = text.lower().split("e")
        return f"{mantissa.replace('.', 'p')}e{abs(int(exponent))}"
    return text.replace(".", "p")


def _backbone(entry: Mapping[str, Any]) -> str:
    """Return the short backbone code used in run names."""
    raw = entry.get("backbone") or entry.get("backbone_code") or entry.get("model")
    if raw is None:
        raise ValueError("Entry needs backbone, backbone_code, or model.")
    text = str(raw)
    code = MODEL_SHORT.get(text, text)
    if "/" in code:
        code = code.rsplit("/", 1)[-1]
    return code.replace(".", "p")


def make_run_name(entry: Mapping[str, Any]) -> str:
    """Build the canonical dot-free run folder name for one configuration."""
    method = str(entry["method"])
    lam_text = "0" if method in ("A", "B") else encode_lam(entry["lam"])
    trial = entry.get("trial") or entry.get("trial_id")
    if trial is None:
        raise ValueError("Entry needs trial or trial_id.")
    name = (
        f"{method}-{_backbone(entry)}-t{entry['track']}"
        f"-s{entry['seed']}-lam{lam_text}"
        f"-lr{encode_lr(entry['lr'])}-e{entry['epochs']}"
        f"-b{entry['batch_size']}-{trial}"
    )
    return name.replace(".", "p")


def config_hash(entry: Mapping[str, Any]) -> str:
    """Return a stable six-character hash of the configuration fields."""
    fields = {
        key: value
        for key, value in entry.items()
        if key not in _EXCLUDED_HASH_FIELDS
    }
    payload = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:6]
