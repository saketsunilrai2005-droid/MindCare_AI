"""Model registry: build, train, save, load (Module D).

Unifies sklearn baselines and Keras models behind one tiny interface, ``predict_proba(texts)``
returning ``(n, n_classes)`` probabilities, so evaluation code does not care which framework
produced them. Keras models are saved in the native ``.keras`` format.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.models.baseline_model import LengthOnlyBaseline, TfidfLogRegBaseline

logger = logging.getLogger(__name__)


class KerasClassifierWrapper:
    """Wraps a trained Keras text classifier (string input) with ``predict_proba``."""

    def __init__(self, model, num_classes: int, from_logits: bool = False, name: str = "keras", batch_size: int = 256) -> None:
        self.model, self.num_classes, self.from_logits, self.name, self.batch_size = model, num_classes, from_logits, name, batch_size

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        from src.models.keras_common import text_dataset
        out = np.asarray(self.model.predict(text_dataset(texts, batch_size=self.batch_size), verbose=0), dtype="float64")
        if self.from_logits:
            e = np.exp(out - out.max(axis=1, keepdims=True)); out = e / e.sum(axis=1, keepdims=True)
        if self.num_classes == 2 and out.ndim == 2 and out.shape[1] == 1:
            out = np.concatenate([1.0 - out, out], axis=1)
        return out

    def save(self, directory: Path) -> Path:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.keras"
        self.model.save(path)
        (directory / "meta.json").write_text(json.dumps(
            {"framework": "keras", "num_classes": self.num_classes, "from_logits": self.from_logits, "name": self.name}), encoding="utf-8")
        return path


def load_classifier(directory: Path):
    """Load a saved classifier directory (sklearn joblib or Keras .keras)."""
    directory = Path(directory)
    if (directory / "model.keras").is_file():
        from src.models.keras_common import require_keras
        _, keras = require_keras()
        import src.models.transformer_classifier as tc
        tc._layers()                                       # registers custom layers before deserialisation
        try:
            import keras_hub  # noqa: F401  (registers KerasHub classes if a pretrained model was saved)
        except ImportError:
            pass
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        model = keras.saving.load_model(directory / "model.keras", compile=False)
        return KerasClassifierWrapper(model, meta["num_classes"], meta.get("from_logits", False), meta.get("name", "keras"))
    if (directory / "model.joblib").is_file():
        import joblib
        return joblib.load(directory / "model.joblib")
    raise FileNotFoundError(f"No saved classifier found in {directory}")


def train_keras_classifier(model, train_texts, y_train, val_texts, y_val, training_cfg: Dict[str, Any],
                           checkpoint_dir: Path, num_classes: int, use_class_weights: bool = False,
                           epochs: Optional[int] = None, batch_size: Optional[int] = None, seed: int = 42) -> Dict[str, List[float]]:
    """Fit with checkpointing, early stopping and LR reduction; returns the history dict."""
    from src.models.keras_common import balanced_sample_weights, default_callbacks, text_dataset
    checkpoint_dir = Path(checkpoint_dir); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    bs = batch_size or training_cfg["batch_size"]
    weights = balanced_sample_weights(y_train) if use_class_weights else None
    train_ds = text_dataset(train_texts, y_train, bs, shuffle=True, seed=seed, sample_weight=weights)
    val_ds = text_dataset(val_texts, y_val, bs)
    callbacks = default_callbacks(str(checkpoint_dir / "best.weights.h5").replace(".weights.h5", ".keras"),
                                  training_cfg["early_stopping_patience"], training_cfg["reduce_lr_patience"],
                                  training_cfg["reduce_lr_factor"])
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs or training_cfg["epochs"], callbacks=callbacks, verbose=2)
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}
