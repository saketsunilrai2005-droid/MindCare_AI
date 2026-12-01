import numpy as np
import pytest

from src.models.baseline_model import LengthOnlyBaseline, TfidfLogRegBaseline
from src.models.model_registry import load_classifier

TEXTS = ["I want to end it all, nobody would miss me"] * 20 + ["Great day at the park with friends"] * 20 + \
        ["I feel hopeless and tired of everything"] * 20 + ["Looking forward to the weekend trip"] * 20
Y = [1] * 20 + [0] * 20 + [1] * 20 + [0] * 20


def test_baseline_fit_predict_save_load(tmp_path):
    m = TfidfLogRegBaseline(min_df=1).fit(TEXTS, Y)
    p = m.predict_proba(["I feel hopeless", "lovely day"])
    assert p.shape == (2, 2) and np.allclose(p.sum(axis=1), 1)
    assert p[0, 1] > p[1, 1]
    m.save(tmp_path); m2 = load_classifier(tmp_path)
    assert np.allclose(m2.predict_proba(["I feel hopeless"]), m.predict_proba(["I feel hopeless"]))


def test_length_only_runs():
    p = LengthOnlyBaseline().fit(TEXTS, Y).predict_proba(["short", "a much longer text " * 20])
    assert p.shape == (2, 2)


def test_missing_model_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_classifier(tmp_path)


def test_shipped_binary_model_if_present():
    from src.config.settings import resolve_root
    d = resolve_root() / "artifacts" / "models" / "binary" / "tfidf_logreg"
    if not (d / "model.joblib").is_file():
        pytest.skip("artifact not trained")
    p = load_classifier(d).predict_proba(["I want to kill myself, I can't go on", "Had pasta for dinner, it was nice"])
    assert p[0, 1] > p[1, 1]
