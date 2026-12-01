"""Classical baselines (Module D): TF-IDF + logistic regression, and a length-only shortcut baseline.

The length-only baseline answers "how much of the accuracy could be explained by post length alone?".
Any deep model must beat it, otherwise its score may reflect writing style rather than content.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class TfidfLogRegBaseline:
    name = "tfidf_logreg"

    def __init__(self, max_features: int = 50000, ngram_range=(1, 2), min_df: int = 3, C: float = 4.0, seed: int = 42) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range), min_df=min_df,
                                      sublinear_tf=True, lowercase=True)),
            ("clf", LogisticRegression(C=C, max_iter=300, class_weight="balanced", random_state=seed)),
        ])
        self.n_classes = None

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfLogRegBaseline":
        self.pipeline.fit(list(texts), np.asarray(labels))
        self.n_classes = len(self.pipeline.named_steps["clf"].classes_)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """(n, n_classes) probabilities."""
        return self.pipeline.predict_proba(list(texts))

    def save(self, directory: Path) -> Path:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(directory: Path) -> "TfidfLogRegBaseline":
        return joblib.load(Path(directory) / "model.joblib")


class LengthOnlyBaseline:
    """Logistic regression on log(characters) and log(words) only - the shortcut check."""
    name = "length_only"

    def __init__(self) -> None:
        self.clf = LogisticRegression(max_iter=300, class_weight="balanced")

    @staticmethod
    def _features(texts: Sequence[str]) -> np.ndarray:
        chars = np.array([len(t) for t in texts], dtype=float)
        words = np.array([len(t.split()) for t in texts], dtype=float)
        return np.log1p(np.stack([chars, words], axis=1))

    def fit(self, texts, labels):
        self.clf.fit(self._features(list(texts)), np.asarray(labels)); return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self._features(list(texts)))

    def save(self, directory: Path) -> Path:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.joblib"; joblib.dump(self, path); return path

    @staticmethod
    def load(directory: Path) -> "LengthOnlyBaseline":
        return joblib.load(Path(directory) / "model.joblib")
