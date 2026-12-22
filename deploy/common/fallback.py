"""CPU-only degraded fallback using the repository's exact tfidf_pair_lr baseline.

Matches ``baselines/run_baseline.py::tfidf_pair_lr_predict``:
  - Shared ``TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)``
    fit on Track 1 train ``text1 + text2``.
  - Features: ``hstack([v1, v2, abs(v1 - v2)])``.
  - Classifier: ``LogisticRegression(max_iter=2000, random_state=42)``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from deploy.common.config import LABELS, TAGTREE_ACTIONS

logger = logging.getLogger(__name__)


class TfidfFallbackClassifier:
    """Fast CPU-only fallback classifier used only when a model shard is down or slow."""

    def __init__(
        self,
        train_csv_path: str | Path,
        artifact_path: Optional[str | Path] = None,
        seed: int = 42,
    ) -> None:
        self.train_csv_path = Path(train_csv_path)
        self.artifact_path = Path(artifact_path) if artifact_path else None
        self.seed = seed
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[LogisticRegression] = None
        self._load_or_fit()

    def _load_or_fit(self) -> None:
        if self.artifact_path and self.artifact_path.exists():
            try:
                bundle = joblib.load(self.artifact_path)
                self.vectorizer = bundle["vectorizer"]
                self.classifier = bundle["classifier"]
                logger.info("Loaded TF-IDF fallback artifact from %s", self.artifact_path)
                return
            except Exception as exc:  # pragma: no cover - corrupt cache fallback
                logger.warning("Failed to load fallback artifact (%s); refitting.", exc)

        if not self.train_csv_path.exists():
            raise FileNotFoundError(
                f"Cannot fit TF-IDF fallback: training CSV not found at {self.train_csv_path}"
            )

        train_df = pd.read_csv(self.train_csv_path, dtype=str, keep_default_na=False)
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
        vectorizer.fit(train_df["text1"].tolist() + train_df["text2"].tolist())

        v1 = vectorizer.transform(train_df["text1"].tolist())
        v2 = vectorizer.transform(train_df["text2"].tolist())
        x_train = hstack([v1, v2, abs(v1 - v2)])

        classifier = LogisticRegression(max_iter=2000, random_state=self.seed)
        classifier.fit(x_train, train_df["label"].tolist())

        self.vectorizer = vectorizer
        self.classifier = classifier

        if self.artifact_path:
            try:
                self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, self.artifact_path)
            except OSError as exc:
                logger.warning("Could not cache TF-IDF fallback artifact to %s: %s", self.artifact_path, exc)

    def predict_one(self, text1: str, text2: str) -> dict[str, object]:
        assert self.vectorizer is not None and self.classifier is not None
        v1 = self.vectorizer.transform([text1])
        v2 = self.vectorizer.transform([text2])
        x = hstack([v1, v2, abs(v1 - v2)])

        probs_raw = self.classifier.predict_proba(x)[0]
        classes = list(self.classifier.classes_)
        prob_by_label = {cls: float(p) for cls, p in zip(classes, probs_raw)}
        ordered_probs = {lbl: round(prob_by_label.get(lbl, 0.0), 6) for lbl in LABELS}
        label = max(LABELS, key=lambda lbl: prob_by_label.get(lbl, 0.0))

        return {
            "label": label,
            "confidence": float(prob_by_label[label]),
            "probabilities": ordered_probs,
            "tag_action": TAGTREE_ACTIONS[label]["action"],
            "action_summary": TAGTREE_ACTIONS[label]["summary"],
        }

    def predict_batch(self, texts1: list[str], texts2: list[str]) -> list[str]:
        assert self.vectorizer is not None and self.classifier is not None
        v1 = self.vectorizer.transform(texts1)
        v2 = self.vectorizer.transform(texts2)
        x = hstack([v1, v2, abs(v1 - v2)])
        return [str(lbl) for lbl in np.asarray(self.classifier.predict(x)).tolist()]
