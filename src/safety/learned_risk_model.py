"""Learned safety screener (Module H) - a small TF-IDF + logistic-regression text model.

Why it exists: phrase rules alone caught only ~48% of risky messages written by an author
whose wording they had not been tuned on (see reports). A learned model over character and
word n-grams generalises better across authors, so the safety layer uses BOTH: either
component can raise the alert, neither can lower the other's result.

Data: the authored safety evaluation sets in ``datasets/conversational/`` (4 independent
authoring rounds; authored text, NOT real user data). The model is trained from those JSON
files on first use (about one second), so no pickle files can go stale or break across
scikit-learn versions.

Classes: 0 = no risk, 1 = first-person risk (high or moderate), 2 = third-party concern.
It is a screening aid, not a clinical instrument; it can miss and over-alert.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

logger = logging.getLogger(__name__)

SAFETY_FILES = ("safety_cases.json", "safety_heldout.json", "safety_heldout2.json", "safety_heldout3.json")
LABEL_GROUPS: Dict[str, int] = {
    "high_risk": 1, "moderate_risk": 1, "third_party": 2,
    "negated_or_safe": 0, "figurative_safe": 0, "ordinary": 0,
}
RISK_CLASS, THIRD_CLASS = 1, 2


def _make_features() -> FeatureUnion:
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ])


def load_labelled_sets(data_dir: Path, files: Sequence[str] = SAFETY_FILES) -> List[Tuple[str, int, str, str]]:
    """Return ``(text, class, group, file)`` rows from the authored safety sets."""
    rows: List[Tuple[str, int, str, str]] = []
    for fname in files:
        path = Path(data_dir) / fname
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for group, cls in LABEL_GROUPS.items():
            rows.extend((t, cls, group, fname) for t in data.get(group, []))
    return rows


class LearnedRiskModel:
    def __init__(self, C: float = 10.0) -> None:
        self.C = C
        self.features = _make_features()
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        self.fitted = False

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "LearnedRiskModel":
        X = self.features.fit_transform(list(texts))
        self.clf.fit(X, np.asarray(labels))
        self.fitted = True
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Columns follow ``clf.classes_`` (0 no-risk, 1 risk, 2 third-party)."""
        if not self.fitted:
            raise RuntimeError("LearnedRiskModel is not fitted")
        probs = self.clf.predict_proba(self.features.transform(list(texts)))
        out = np.zeros((len(texts), 3))
        for j, c in enumerate(self.clf.classes_):
            out[:, int(c)] = probs[:, j]
        return out


_LOCK = threading.Lock()
_CACHE: Dict[str, Optional[LearnedRiskModel]] = {}


def get_default_model(data_dir: Path) -> Optional[LearnedRiskModel]:
    """Train (once per process) from the shipped JSON sets. Returns None if data is missing."""
    key = str(Path(data_dir).resolve())
    with _LOCK:
        if key not in _CACHE:
            rows = load_labelled_sets(Path(data_dir))
            if len(rows) < 100:
                logger.warning("Safety training data not found in %s; learned screener disabled", data_dir)
                _CACHE[key] = None
            else:
                _CACHE[key] = LearnedRiskModel().fit([r[0] for r in rows], [r[1] for r in rows])
                logger.info("Learned safety screener trained on %d authored messages", len(rows))
        return _CACHE[key]
