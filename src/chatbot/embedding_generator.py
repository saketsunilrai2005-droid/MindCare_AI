"""Sentence encoders for semantic retrieval (Modules E/F).

All encoders share one interface so they can be compared fairly on the validation set:

    fit(texts, groups=None)   learn from texts (groups = intent ids, used by supervised encoders)
    encode(texts) -> float32 array (n, d), L2-normalised, so cosine similarity = dot product
    save(dir) / load(dir)

Encoders
* ``tfidf``  : character + word n-gram TF-IDF (lexical baseline = Paper 2's "Approach 2" idea).
* ``lsa``    : TF-IDF + truncated SVD (latent semantic analysis); can learn word co-occurrence
               from the real mental-health corpus (dataset B), so related words land close together.
* ``keras_siamese`` : TensorFlow/Keras supervised-contrastive sentence encoder (see
               ``src/models/sentence_encoder.py``), the TF-native analogue of Paper 2's SBERT recipe.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


class BaseEncoder:
    name = "base"

    def fit(self, texts: Sequence[str], groups: Optional[Sequence[Any]] = None) -> "BaseEncoder":
        raise NotImplementedError

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, directory: Path) -> "BaseEncoder":
        raise NotImplementedError


def _l2(a: np.ndarray) -> np.ndarray:
    return normalize(np.asarray(a, dtype=np.float32), norm="l2", axis=1)


def _clean(texts: Sequence[str]) -> List[str]:
    return [t if isinstance(t, str) else "" for t in texts]


class TfidfEncoder(BaseEncoder):
    name = "tfidf"

    def __init__(self, char_ngram_range=(2, 5), word_ngram_range=(1, 2)) -> None:
        self.char_ngram_range, self.word_ngram_range = tuple(char_ngram_range), tuple(word_ngram_range)
        self.features = FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=self.char_ngram_range, sublinear_tf=True, lowercase=True)),
            ("word", TfidfVectorizer(ngram_range=self.word_ngram_range, sublinear_tf=True, lowercase=True)),
        ])
        self.fitted = False

    def fit(self, texts, groups=None):
        self.features.fit(_clean(texts))
        self.fitted = True
        return self

    def encode(self, texts):
        if not self.fitted:
            raise RuntimeError("Encoder not fitted")
        m = self.features.transform(_clean(texts))
        return _l2(m.toarray())

    def save(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"features": self.features, "char": self.char_ngram_range, "word": self.word_ngram_range},
                    directory / "encoder.joblib")
        (directory / "meta.json").write_text(json.dumps({"type": self.name}), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        blob = joblib.load(Path(directory) / "encoder.joblib")
        enc = cls(blob["char"], blob["word"]); enc.features = blob["features"]; enc.fitted = True
        return enc


class LsaEncoder(BaseEncoder):
    name = "lsa"

    def __init__(self, n_components: int = 128, ngram_range=(1, 2)) -> None:
        self.n_components, self.ngram_range = n_components, tuple(ngram_range)
        self.tfidf = TfidfVectorizer(ngram_range=self.ngram_range, sublinear_tf=True, min_df=2, max_features=60000)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.fitted = False

    def fit(self, texts, groups=None):
        X = self.tfidf.fit_transform(_clean(texts))
        k = min(self.n_components, X.shape[1] - 1)
        self.svd.set_params(n_components=k)
        self.svd.fit(X)
        self.fitted = True
        return self

    def encode(self, texts):
        if not self.fitted:
            raise RuntimeError("Encoder not fitted")
        Z = self.svd.transform(self.tfidf.transform(_clean(texts)))
        return _l2(Z)

    def save(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"tfidf": self.tfidf, "svd": self.svd, "n": self.n_components, "ng": self.ngram_range},
                    directory / "encoder.joblib")
        (directory / "meta.json").write_text(json.dumps({"type": self.name}), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        blob = joblib.load(Path(directory) / "encoder.joblib")
        enc = cls(blob["n"], blob["ng"]); enc.tfidf, enc.svd, enc.fitted = blob["tfidf"], blob["svd"], True
        return enc


def get_encoder_class(name: str):
    if name == "tfidf":
        return TfidfEncoder
    if name == "lsa":
        return LsaEncoder
    if name == "keras_siamese":
        from src.models.sentence_encoder import KerasSiameseEncoder  # lazy: needs TensorFlow
        return KerasSiameseEncoder
    if name == "keras_hub_bert":
        from src.models.sentence_encoder import KerasHubBertEncoder  # lazy: needs TensorFlow + keras-hub
        return KerasHubBertEncoder
    raise ValueError(f"Unknown encoder '{name}'")


def load_encoder(directory: Path) -> BaseEncoder:
    """Load any saved encoder using its ``meta.json`` type tag."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    return get_encoder_class(meta["type"]).load(directory)
