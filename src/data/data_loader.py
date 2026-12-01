"""Module A - dataset loading.

Loads a CSV described in ``configs/data.yaml``. It never guesses column names:
if the file does not match the configuration, the validator (next step) fails
loudly rather than the loader silently picking a different column.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config.settings import DatasetConfig, Settings

logger = logging.getLogger(__name__)


class DatasetLoadError(RuntimeError):
    """Raised when a dataset file is missing or cannot be parsed."""


def dataset_path(settings: Settings, name: str) -> Path:
    return settings.raw_dir / settings.dataset(name).file


def load_raw_dataset(settings: Settings, name: str,
                     nrows: Optional[int] = None) -> pd.DataFrame:
    """Read the raw CSV for ``name`` exactly as stored (no cleaning).

    ``nrows`` is for quick smoke tests only.
    """
    cfg: DatasetConfig = settings.dataset(name)
    path = dataset_path(settings, name)
    if not path.is_file():
        raise DatasetLoadError(
            f"Dataset file not found: {path}. Place '{cfg.file}' in {settings.raw_dir}."
        )
    try:
        df = pd.read_csv(path, nrows=nrows)
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as exc:
        raise DatasetLoadError(f"Could not parse {path}: {exc}") from exc

    # Drop leftover index columns declared in the config (only if they exist).
    to_drop = [c for c in cfg.drop_columns if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)
    logger.info("Loaded '%s': %d rows, columns=%s", name, len(df), list(df.columns))
    return df
