"""Keras (Bi)LSTM text classifier (Module D) - the sequential deep-learning model.

    raw string -> TextVectorization -> Embedding(mask) -> (Bi)LSTM -> Dropout -> Dense -> Dropout -> output

The vectoriser is INSIDE the model, so the saved model accepts raw strings and training/inference
preprocessing can never drift apart. Binary tasks use a sigmoid head, multiclass a softmax head.
Reference: Paper 1 used Embedding(128) -> LSTM(64) -> Dropout(0.5) -> Dense(sigmoid).
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

from src.models.keras_common import make_text_vectorizer, require_keras


def build_lstm_classifier(train_texts: Sequence[str], num_classes: int, vec_cfg: Dict[str, Any],
                          lstm_cfg: Dict[str, Any], learning_rate: float = 1e-3):
    """Return a compiled Keras model. ``num_classes == 2`` -> single sigmoid unit."""
    _, keras = require_keras()
    L = keras.layers
    vec = make_text_vectorizer(train_texts, vec_cfg["max_tokens"], vec_cfg["max_len"])
    vocab = vec.vocabulary_size()

    inputs = keras.Input(shape=(), dtype="string", name="text")
    x = vec(inputs)
    x = L.Embedding(vocab, lstm_cfg["embedding_dim"], mask_zero=True, name="embedding")(x)
    rnn = L.LSTM(lstm_cfg["lstm_units"], name="lstm")
    x = L.Bidirectional(rnn, name="bilstm")(x) if lstm_cfg.get("bidirectional", True) else rnn(x)
    x = L.Dropout(lstm_cfg["dropout"])(x)
    x = L.Dense(64, activation="relu")(x)
    x = L.Dropout(lstm_cfg["dropout"])(x)
    if num_classes == 2:
        outputs = L.Dense(1, activation="sigmoid", name="prob")(x)
        loss, metrics = "binary_crossentropy", ["accuracy"]
    else:
        outputs = L.Dense(num_classes, activation="softmax", name="probs")(x)
        loss, metrics = "sparse_categorical_crossentropy", ["accuracy"]
    model = keras.Model(inputs, outputs, name="bilstm_classifier")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=loss, metrics=metrics)
    return model
