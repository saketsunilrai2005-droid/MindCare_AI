"""Shared Keras helpers (Module D). TensorFlow is imported lazily so the rest of the project
(data, screening, safety, retrieval with TF-IDF/LSA, the app) works without it.

Requires Keras 3 (TensorFlow >= 2.16, the default in current Google Colab).
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def require_keras():
    """Return ``(tf, keras)`` or raise a clear error."""
    try:
        import tensorflow as tf
        import keras
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("TensorFlow/Keras is required for this component. In Colab it is pre-installed; "
                          "locally run: pip install tensorflow") from exc
    major = int(str(keras.__version__).split(".")[0])
    if major < 3:  # pragma: no cover
        raise ImportError(f"Keras 3 is required (found {keras.__version__}). Use TensorFlow >= 2.16.")
    return tf, keras


def make_text_vectorizer(train_texts: Sequence[str], max_tokens: int, max_len: int, batch_size: int = 512):
    """TextVectorization layer adapted on ``train_texts`` ONLY (no leakage from validation/test).

    Default standardisation lowercases and strips punctuation but keeps negation words
    ("not", "dont"), which matter for meaning.
    """
    tf, keras = require_keras()
    vec = keras.layers.TextVectorization(max_tokens=max_tokens, output_mode="int",
                                         output_sequence_length=max_len, name="text_vectorizer")
    ds = tf.data.Dataset.from_tensor_slices([str(t) for t in train_texts]).batch(batch_size)
    vec.adapt(ds)
    return vec


def safe_text(t) -> str:
    """Texts that would vectorise to zero tokens (empty / punctuation-only) become 'unk', avoiding
    fully-masked sequences (NaN in masked pooling, fragile cuDNN LSTM path)."""
    s = t if isinstance(t, str) else ("" if t is None else str(t))
    return s if re.search(r"[^\W_]", s) else "unk"


def text_dataset(texts: Sequence[str], labels: Optional[Sequence[int]] = None, batch_size: int = 64,
                 shuffle: bool = False, seed: int = 42, sample_weight: Optional[Sequence[float]] = None):
    """tf.data pipeline over raw strings (the models contain their own vectoriser)."""
    tf, _ = require_keras()
    x = [safe_text(t) for t in texts]
    if labels is None:
        ds = tf.data.Dataset.from_tensor_slices(x)
    else:
        y = np.asarray(labels)
        tensors = (x, y) if sample_weight is None else (x, y, np.asarray(sample_weight, dtype="float32"))
        ds = tf.data.Dataset.from_tensor_slices(tensors)
    if shuffle:
        ds = ds.shuffle(min(len(x), 50000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def balanced_sample_weights(labels: Sequence[int]) -> np.ndarray:
    """Inverse-frequency weights (mean 1.0) to counter class imbalance."""
    y = np.asarray(labels)
    classes, counts = np.unique(y, return_counts=True)
    w_class = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
    return np.array([w_class[v] for v in y], dtype="float32")


def default_callbacks(checkpoint_path: str, patience: int, lr_patience: int, lr_factor: float,
                      monitor: str = "val_loss") -> List[Any]:
    _, keras = require_keras()
    return [
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor=monitor, save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor=monitor, patience=patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=lr_factor, patience=lr_patience, verbose=1),
    ]
