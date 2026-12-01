"""Keras tests: skipped automatically when TensorFlow is not installed (they run in Colab)."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

TEXTS = ["i feel sad and alone", "great day with friends", "i hate everything", "so happy today"] * 20
Y = np.array([1, 0, 1, 0] * 20)
VEC = {"max_tokens": 500, "max_len": 12}


def test_lstm_shapes_and_roundtrip(tmp_path):
    from src.models.lstm_model import build_lstm_classifier
    from src.models.model_registry import KerasClassifierWrapper, load_classifier
    m = build_lstm_classifier(TEXTS, 2, VEC, {"embedding_dim": 8, "lstm_units": 4, "bidirectional": True, "dropout": 0.1})
    m.fit(tf.constant(TEXTS), Y, epochs=1, verbose=0)
    w = KerasClassifierWrapper(m, 2); p = w.predict_proba(["i feel sad", "nice day"])
    assert p.shape == (2, 2) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    w.save(tmp_path); p2 = load_classifier(tmp_path).predict_proba(["i feel sad", "nice day"])
    assert np.allclose(p, p2, atol=1e-5)


def test_transformer_multiclass_roundtrip(tmp_path):
    from src.models.model_registry import KerasClassifierWrapper, load_classifier
    from src.models.transformer_classifier import build_transformer_classifier
    y3 = np.array([0, 1, 2, 1] * 20)
    m = build_transformer_classifier(TEXTS, 3, VEC, {"embedding_dim": 8, "num_heads": 2, "ff_dim": 16, "num_layers": 1, "dropout": 0.1})
    m.fit(tf.constant(TEXTS), y3, epochs=1, verbose=0)
    w = KerasClassifierWrapper(m, 3); p = w.predict_proba(["i feel sad"]); assert p.shape == (1, 3)
    w.save(tmp_path); assert np.allclose(load_classifier(tmp_path).predict_proba(["i feel sad"]), p, atol=1e-5)


def test_supcon_loss_finite_and_lower_for_clustered():
    from src.models.sentence_encoder import supcon_loss_fn
    f = supcon_loss_fn(0.1)
    labels = tf.constant([0, 0, 1, 1])
    good = tf.math.l2_normalize(tf.constant([[1., 0], [.99, .1], [0, 1.], [.1, .99]]), axis=1)
    bad = tf.math.l2_normalize(tf.constant([[1., 0], [0, 1.], [.99, .1], [.1, .99]]), axis=1)
    lg, lb = float(f(labels, good)), float(f(labels, bad))
    assert np.isfinite(lg) and np.isfinite(lb) and lg < lb


def test_siamese_encoder_unit_vectors(tmp_path):
    from src.models.sentence_encoder import KerasSiameseEncoder
    cfg = {"embedding_dim": 8, "output_dim": 8, "lstm_units": 4, "max_len": 10, "max_tokens": 300, "epochs": 1,
           "batch_size": 8, "augment_copies": 1}
    texts = ["i feel sad", "i am so down", "great day", "lovely weather"] * 10
    groups = ["a", "a", "b", "b"] * 10
    enc = KerasSiameseEncoder(cfg).fit(texts, groups)
    v = enc.encode(["hello there", "sad"]); assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
    enc.save(tmp_path); v2 = KerasSiameseEncoder.load(tmp_path).encode(["hello there", "sad"])
    assert np.allclose(v, v2, atol=1e-4)


def test_siamese_handles_empty_and_punctuation(tmp_path):
    from src.models.sentence_encoder import KerasSiameseEncoder
    cfg = {"embedding_dim": 8, "output_dim": 8, "lstm_units": 4, "max_len": 10, "max_tokens": 300, "epochs": 1, "batch_size": 8, "augment_copies": 1}
    enc = KerasSiameseEncoder(cfg).fit(["i feel sad", "so down", "great day", "nice weather"] * 10, ["a", "a", "b", "b"] * 10)
    assert np.isfinite(enc.encode(["", "???", "..."])).all()
