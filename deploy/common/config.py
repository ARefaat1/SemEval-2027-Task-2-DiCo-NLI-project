"""Configuration and recorded ens_cv5_slsqp_check calibration constants for TagTree.

Calibration values are copied verbatim from
``experiments/ens_cv5_slsqp_check/ensemble_config.json`` with zero dev recalibration.
The lexical model (recorded weight 1.3010426069826053e-17) is omitted because
verified offline testing on Track 1 dev showed 0/660 prediction changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

LABELS: tuple[str, ...] = (
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
)

# Exact recorded calibration from experiments/ens_cv5_slsqp_check/ensemble_config.json
ENSEMBLE_ID = "ens_cv5_slsqp_check"
CALIBRATION_VERSION = "recorded_v1_no_recal"
BLEND_MODE = "probs"

SHARD_ORDER: tuple[str, ...] = ("deberta", "roberta", "modernbert")

SHARD_META: dict[str, dict[str, object]] = {
    "deberta": {
        "model_name": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "release_prefix": "deberta_v3_base_nli",
        "weight": 0.4701942497807722,
        "temperature": 1.3875817724486865,
        "folds": 5,
    },
    "roberta": {
        "model_name": "cross-encoder/nli-roberta-base",
        "release_prefix": "roberta_base_nli",
        "weight": 0.35357563974240613,
        "temperature": 1.4101378985528186,
        "folds": 5,
    },
    "modernbert": {
        "model_name": "answerdotai/ModernBERT-base",
        "release_prefix": "modernbert_base",
        "weight": 0.17623011047682163,
        "temperature": 1.1529368850236923,
        "folds": 5,
    },
}

SYMMETRIC_B_EQ: float = 0.30000000000000004
SYMMETRIC_B_NEG: float = -0.5

TAGTREE_ACTIONS: dict[str, dict[str, str]] = {
    "EQUIVALENCE": {
        "action": "MERGE_SYNONYMS",
        "summary": "Merge Tag A and Tag B as equivalent synonyms",
    },
    "FORWARD_ENTAILMENT": {
        "action": "LINK_A_CHILD_OF_B",
        "summary": "Place Tag A under Tag B (Tag A is more specific than Tag B)",
    },
    "BACKWARD_ENTAILMENT": {
        "action": "LINK_B_CHILD_OF_A",
        "summary": "Place Tag B under Tag A (Tag B is more specific than Tag A)",
    },
    "NEGATIVE_OTHER": {
        "action": "KEEP_SEPARATE",
        "summary": "Keep Tag A and Tag B separate (no taxonomic entailment)",
    },
}


@dataclass(frozen=True)
class ApiSettings:
    replica_id: str
    api_key: str
    max_text_chars: int
    max_batch_size: int
    shard_urls: dict[str, str]
    shard_timeout_seconds: float
    shard_max_retries: int
    redis_url: str
    cache_ttl_seconds: int
    database_url: str
    train_csv_path: str
    fallback_artifact_path: str

    @classmethod
    def from_env(cls) -> "ApiSettings":
        return cls(
            replica_id=os.getenv("REPLICA_ID", os.getenv("HOSTNAME", "ensemble-api-local")),
            api_key=os.getenv("TAGTREE_API_KEY", ""),
            max_text_chars=int(os.getenv("MAX_TEXT_CHARS", "256")),
            max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "50")),
            shard_urls={
                "deberta": os.getenv("SHARD_DEBERTA_URL", "http://shard-deberta:8001").rstrip("/"),
                "roberta": os.getenv("SHARD_ROBERTA_URL", "http://shard-roberta:8002").rstrip("/"),
                "modernbert": os.getenv("SHARD_MODERNBERT_URL", "http://shard-modernbert:8003").rstrip("/"),
            },
            shard_timeout_seconds=float(os.getenv("SHARD_TIMEOUT_SECONDS", "8.0")),
            shard_max_retries=int(os.getenv("SHARD_MAX_RETRIES", "1")),
            redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")),
            database_url=os.getenv("DATABASE_URL", ""),
            train_csv_path=os.getenv(
                "FALLBACK_TRAIN_CSV",
                "final_data/train/dico_nli_train_track1_reference.csv",
            ),
            fallback_artifact_path=os.getenv(
                "FALLBACK_ARTIFACT_PATH",
                "deploy/fallback_cache/tfidf_pair_lr_seed42.joblib",
            ),
        )
