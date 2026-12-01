"""TensorFlow/Keras sentence encoder trained with a supervised-contrastive loss (Modules E/F).

This is the TF-native adaptation of Paper 2's Sentence-BERT recipe (Siamese encoder, mean
pooling, cosine similarity), with two deliberate differences, documented in the report:

* Paper 2 trains prompt->response pairs but at inference compares user text with PROMPTS
  (a train/inference mismatch). Here the encoder is trained on prompt<->prompt paraphrases of
  the same intent, which is exactly how it is used at inference.
* Instead of hand-set graded similarity labels (0.9 / 0.1 ...) it uses the supervised
  contrastive loss (Khosla et al., 2020) with in-batch negatives, which needs no arbitrary label values.

    raw string -> TextVectorization -> Embedding(mask) -> BiLSTM -> masked mean pool -> Dense -> L2-normalise

Because L2-normalised vectors are compared by dot product, cosine similarity = a . b.
Optionally the 7 emotion classes of dataset B give an extra supervised signal so the encoder
sees real emotional vocabulary (the authored knowledge base alone is tiny).
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.chatbot.embedding_generator import BaseEncoder
from src.models.keras_common import make_text_vectorizer, require_keras, safe_text

logger = logging.getLogger(__name__)


def supcon_loss_fn(temperature: float):
    """Return a Keras loss ``f(group_ids, embeddings)`` implementing supervised contrastive loss.

    For anchor i with positives P(i) (same group, j != i):
        L_i = -1/|P(i)| * sum_{p in P(i)} log( exp(z_i.z_p / t) / sum_{a != i} exp(z_i.z_a / t) )
    Anchors without any positive in the batch are ignored.
    """
    _, keras = require_keras()
    ops = keras.ops

    def loss(y_true, y_pred):
        labels = ops.reshape(ops.cast(y_true, "int32"), (-1,))
        n = ops.shape(y_pred)[0]
        sim = ops.matmul(y_pred, ops.transpose(y_pred)) / temperature
        sim = sim - ops.stop_gradient(ops.max(sim, axis=1, keepdims=True))
        not_self = 1.0 - ops.eye(n, dtype=sim.dtype)
        same = ops.cast(ops.equal(ops.expand_dims(labels, 1), ops.expand_dims(labels, 0)), sim.dtype)
        pos_mask = same * not_self
        exp_sim = ops.exp(sim) * not_self
        log_prob = sim - ops.log(ops.sum(exp_sim, axis=1, keepdims=True) + 1e-9)
        pos_count = ops.sum(pos_mask, axis=1)
        mean_log_prob_pos = ops.sum(pos_mask * log_prob, axis=1) / ops.maximum(pos_count, 1.0)
        has_pos = ops.cast(pos_count > 0, sim.dtype)
        return -ops.sum(mean_log_prob_pos * has_pos) / ops.maximum(ops.sum(has_pos), 1.0)

    return loss


def word_dropout(text: str, rng: random.Random, p: float = 0.2) -> str:
    """Cheap augmentation: drop each word with probability p (never returns an empty string)."""
    words = text.split()
    kept = [w for w in words if rng.random() > p]
    return " ".join(kept) if kept else text


def build_encoder_model(vectorizer, cfg: Dict[str, Any]):
    _, keras = require_keras()
    L = keras.layers
    inputs = keras.Input(shape=(), dtype="string", name="text")
    x = vectorizer(inputs)
    x = L.Embedding(vectorizer.vocabulary_size(), cfg["embedding_dim"], mask_zero=True)(x)
    x = L.Bidirectional(L.LSTM(cfg["lstm_units"], return_sequences=True))(x)
    x = L.GlobalAveragePooling1D()(x)                      # mask-aware mean pooling
    x = L.Dense(cfg["output_dim"])(x)
    x = L.UnitNormalization(axis=-1, name="l2_normalise")(x)
    return keras.Model(inputs, x, name="sentence_encoder")


class KerasSiameseEncoder(BaseEncoder):
    name = "keras_siamese"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, seed: int = 42) -> None:
        self.cfg = cfg or {}
        self.seed = seed
        self.model = None
        self.history: Dict[str, List[float]] = {}
        self.fitted = False

    def fit(self, texts: Sequence[str], groups: Optional[Sequence[Any]] = None,
            extra_texts: Optional[Sequence[str]] = None, extra_groups: Optional[Sequence[Any]] = None,
            epochs: Optional[int] = None) -> "KerasSiameseEncoder":
        tf, keras = require_keras()
        if groups is None:
            raise ValueError("KerasSiameseEncoder needs intent ids (groups) for supervised contrastive training")
        cfg = self.cfg
        rng = random.Random(self.seed)

        # integer ids for authored groups; dataset-B groups live in a separate id range
        uniq = {g: i for i, g in enumerate(sorted(set(groups)))}
        base_texts, base_ids = [safe_text(t) for t in texts], [uniq[g] for g in groups]
        aug_texts, aug_ids = [], []
        for t, i in zip(base_texts, base_ids):
            for _ in range(cfg.get("augment_copies", 6)):
                aug_texts.append(word_dropout(t, rng)); aug_ids.append(i)
        train_x = (base_texts + aug_texts) * max(1, int(cfg.get("kb_repeat", 4) if extra_texts else 1))
        train_y = (base_ids + aug_ids) * max(1, int(cfg.get("kb_repeat", 4) if extra_texts else 1))
        vocab_corpus = list(base_texts)
        if extra_texts is not None and len(extra_texts):
            offset = 10_000
            eg = {g: offset + i for i, g in enumerate(sorted(set(extra_groups)))}
            extra_texts = [safe_text(t) for t in extra_texts]
            train_x += list(extra_texts); train_y += [eg[g] for g in extra_groups]
            vocab_corpus += list(extra_texts)

        vec = make_text_vectorizer(vocab_corpus, cfg.get("max_tokens", 12000), cfg.get("max_len", 40))
        self.model = build_encoder_model(vec, cfg)
        self.model.compile(optimizer=keras.optimizers.Adam(cfg.get("learning_rate", 2e-3)),
                           loss=supcon_loss_fn(cfg.get("temperature", 0.1)))
        order = list(range(len(train_x))); rng.shuffle(order)
        x = np.array([train_x[i] for i in order], dtype=object); y = np.array([train_y[i] for i in order], dtype="int32")
        ds = (tf.data.Dataset.from_tensor_slices((list(x), y))
              .shuffle(len(x), seed=self.seed, reshuffle_each_iteration=True)
              .batch(min(cfg.get("batch_size", 64), len(x)), drop_remainder=True).prefetch(tf.data.AUTOTUNE))
        hist = self.model.fit(ds, epochs=epochs or cfg.get("epochs", 40), verbose=2)
        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        self.fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self.fitted or self.model is None:
            raise RuntimeError("Encoder not fitted")
        from src.models.keras_common import text_dataset
        out = self.model.predict(text_dataset(list(texts), batch_size=256), verbose=0)
        return np.asarray(out, dtype=np.float32)

    def save(self, directory: Path) -> None:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / "encoder.keras")
        (directory / "meta.json").write_text(json.dumps({"type": self.name}), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "KerasSiameseEncoder":
        _, keras = require_keras()
        enc = cls()
        enc.model = keras.saving.load_model(Path(directory) / "encoder.keras", compile=False)
        enc.fitted = True
        return enc


class KerasHubBertEncoder(BaseEncoder):
    """Pretrained BERT sentence encoder via KerasHub (TensorFlow backend): mean-pooled token states.

    The backbone is used frozen (no fine-tuning), so ``fit`` only loads weights. Needs internet the
    first time to download the preset. The vectors are L2-normalised, so cosine = dot product.
    This is the pretrained counterpart of Paper 2's Sentence-BERT; the validation set decides
    whether it beats the lightweight encoders.
    """
    name = "keras_hub_bert"

    def __init__(self, preset: str = "bert_base_en_uncased", max_len: int = 64, batch_size: int = 64) -> None:
        self.preset, self.max_len, self.batch_size = preset, max_len, batch_size
        self.pre = None
        self.backbone = None
        self.fitted = False

    def _load(self) -> None:
        require_keras()
        import keras_hub
        self.pre = keras_hub.models.BertTextClassifierPreprocessor.from_preset(self.preset, sequence_length=self.max_len)
        self.backbone = keras_hub.models.BertBackbone.from_preset(self.preset)
        self.fitted = True

    def fit(self, texts, groups=None, **kwargs):
        self._load()
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self.fitted:
            self._load()
        tf, _ = require_keras()
        clean = [t if isinstance(t, str) and t.strip() else "." for t in texts]
        outs = []
        for i in range(0, len(clean), self.batch_size):
            batch = self.pre(tf.constant(clean[i:i + self.batch_size]))
            hidden = self.backbone(batch)["sequence_output"]
            mask = tf.cast(batch["padding_mask"], hidden.dtype)[..., None]
            pooled = tf.reduce_sum(hidden * mask, axis=1) / tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
            outs.append(pooled.numpy())
        v = np.concatenate(outs, axis=0).astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def save(self, directory: Path) -> None:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        (directory / "meta.json").write_text(json.dumps({"type": self.name, "preset": self.preset, "max_len": self.max_len}), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "KerasHubBertEncoder":
        meta = json.loads((Path(directory) / "meta.json").read_text(encoding="utf-8"))
        enc = cls(meta["preset"], meta.get("max_len", 64))
        enc._load()
        return enc
