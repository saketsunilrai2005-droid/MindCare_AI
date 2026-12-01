"""Reproducibility helper: seed every random number generator we use."""
from __future__ import annotations

import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) TensorFlow.

    TensorFlow is imported lazily so that data-only phases and unit tests run
    without it. Full bit-for-bit GPU determinism is not guaranteed by seeding
    alone; see ``tf.config.experimental.enable_op_determinism`` in Phase 4.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # noqa: WPS433 (lazy import is intentional)
        tf.random.set_seed(seed)
        logger.info("Seeded Python, NumPy and TensorFlow with %d", seed)
    except ImportError:
        logger.info("Seeded Python and NumPy with %d (TensorFlow not installed)", seed)
