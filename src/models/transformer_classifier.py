"""Transformer text classifiers in Keras (Module D).

Two options, both TensorFlow/Keras-native:

1. ``build_transformer_classifier``  a small Transformer ENCODER trained from scratch
   (token + position embeddings, multi-head self-attention, feed-forward, layer norm, masked
   mean pooling). Needs no downloads, trains in minutes on a Colab GPU, and has no hidden
   dependency on another framework.
2. ``build_keras_hub_classifier``    OPTIONAL fine-tuning of pretrained DistilBERT through KerasHub
   (TF backend). Needs internet to fetch weights, so it is disabled by default and every call is
   wrapped so a failure falls back to option 1 (see ``scripts/train_classifiers.py``).

Self-attention (Vaswani et al., 2017):  Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from src.models.keras_common import make_text_vectorizer, require_keras

_tf, _keras = None, None


def _register():
    """Define (once) and return the custom layers; they are registered for save/load."""
    global _tf, _keras
    if _keras is not None:
        return
    _tf, _keras = require_keras()


def _layers():
    _register()
    keras = _keras
    ops = keras.ops

    @keras.saving.register_keras_serializable(package="mindcare")
    class TokenAndPositionEmbedding(keras.layers.Layer):
        def __init__(self, max_len, vocab_size, embed_dim, **kwargs):
            super().__init__(**kwargs)
            self.max_len, self.vocab_size, self.embed_dim = max_len, vocab_size, embed_dim
            self.token_emb = keras.layers.Embedding(vocab_size, embed_dim)
            self.pos_emb = keras.layers.Embedding(max_len, embed_dim)

        def call(self, tokens):
            positions = ops.arange(0, ops.shape(tokens)[1], dtype="int32")
            return self.token_emb(tokens) + self.pos_emb(positions)

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"max_len": self.max_len, "vocab_size": self.vocab_size, "embed_dim": self.embed_dim})
            return cfg

    @keras.saving.register_keras_serializable(package="mindcare")
    class TransformerBlock(keras.layers.Layer):
        def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
            super().__init__(**kwargs)
            self.embed_dim, self.num_heads, self.ff_dim, self.dropout_rate = embed_dim, num_heads, ff_dim, dropout
            self.att = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(1, embed_dim // num_heads))
            self.ffn = keras.Sequential([keras.layers.Dense(ff_dim, activation="relu"), keras.layers.Dense(embed_dim)])
            self.norm1 = keras.layers.LayerNormalization(epsilon=1e-6)
            self.norm2 = keras.layers.LayerNormalization(epsilon=1e-6)
            self.drop1 = keras.layers.Dropout(dropout)
            self.drop2 = keras.layers.Dropout(dropout)

        def call(self, inputs, training=False):
            x, attn_mask = inputs                       # attn_mask: (batch, T, T) int
            a = self.att(x, x, attention_mask=attn_mask, training=training)
            x = self.norm1(x + self.drop1(a, training=training))
            f = self.ffn(x)
            return self.norm2(x + self.drop2(f, training=training))

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads, "ff_dim": self.ff_dim, "dropout": self.dropout_rate})
            return cfg

    @keras.saving.register_keras_serializable(package="mindcare")
    class PaddingMask(keras.layers.Layer):
        """(batch, T) token ids -> (batch, T, T) attention mask that hides padding (id 0)."""
        def call(self, tokens):
            m = ops.cast(ops.not_equal(tokens, 0), "int32")
            return ops.expand_dims(m, 1) * ops.expand_dims(m, 2)

    @keras.saving.register_keras_serializable(package="mindcare")
    class MaskedMeanPooling(keras.layers.Layer):
        def call(self, inputs):
            x, tokens = inputs
            m = ops.cast(ops.not_equal(tokens, 0), x.dtype)
            summed = ops.sum(x * ops.expand_dims(m, -1), axis=1)
            return summed / ops.maximum(ops.sum(m, axis=1, keepdims=True), 1.0)

    return TokenAndPositionEmbedding, TransformerBlock, PaddingMask, MaskedMeanPooling


def build_transformer_classifier(train_texts: Sequence[str], num_classes: int, vec_cfg: Dict[str, Any],
                                 tf_cfg: Dict[str, Any], learning_rate: float = 1e-3):
    """Small from-scratch Transformer encoder classifier (compiled)."""
    _register()
    keras = _keras
    L = keras.layers
    TokPos, Block, PadMask, MeanPool = _layers()
    vec = make_text_vectorizer(train_texts, vec_cfg["max_tokens"], vec_cfg["max_len"])
    vocab, max_len, d = vec.vocabulary_size(), vec_cfg["max_len"], tf_cfg["embedding_dim"]

    inputs = keras.Input(shape=(), dtype="string", name="text")
    tokens = vec(inputs)
    mask = PadMask(name="padding_mask")(tokens)
    x = TokPos(max_len, vocab, d, name="tok_pos")(tokens)
    for i in range(tf_cfg["num_layers"]):
        x = Block(d, tf_cfg["num_heads"], tf_cfg["ff_dim"], tf_cfg["dropout"], name=f"block_{i}")([x, mask])
    x = MeanPool(name="pool")([x, tokens])
    x = L.Dropout(0.2)(x)
    x = L.Dense(64, activation="relu")(x)
    if num_classes == 2:
        out = L.Dense(1, activation="sigmoid", name="prob")(x)
        loss = "binary_crossentropy"
    else:
        out = L.Dense(num_classes, activation="softmax", name="probs")(x)
        loss = "sparse_categorical_crossentropy"
    model = keras.Model(inputs, out, name="transformer_classifier")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=loss, metrics=["accuracy"])
    return model


def build_keras_hub_classifier(num_classes: int, preset: str, max_len: int, learning_rate: float):
    """OPTIONAL pretrained DistilBERT via KerasHub. Raises on any problem so callers can fall back.

    The returned model takes raw strings and outputs LOGITS; use softmax/sigmoid on predictions.
    """
    _register()
    keras = _keras
    try:
        import keras_hub
    except ImportError as exc:
        raise ImportError("keras_hub is not installed. In Colab: pip install -U keras-hub") from exc
    preprocessor = keras_hub.models.DistilBertTextClassifierPreprocessor.from_preset(preset, sequence_length=max_len)
    model = keras_hub.models.DistilBertTextClassifier.from_preset(preset, num_classes=num_classes, preprocessor=preprocessor)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return model
