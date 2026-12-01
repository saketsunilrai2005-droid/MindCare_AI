"""Module B - end-to-end data preparation pipeline.

load -> validate -> clean -> split -> save, with an audit report and the saved
preprocessing configuration that inference must reuse.

Outputs per dataset (under ``datasets/processed/<name>/``):
    train.csv, validation.csv, test.csv, full_clean.csv
    cleaning_report.json, preprocessing_config.json
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.config.settings import Settings
from src.data.data_cleaner import clean_dataset
from src.data.data_loader import load_raw_dataset
from src.data.data_splitter import stratified_split
from src.data.data_validator import validate_dataset
from src.preprocessing.text_cleaner import TextCleaner
from src.utils.file_utils import ensure_dir, save_json

logger = logging.getLogger(__name__)


def prepare_dataset(settings: Settings, name: str,
                    nrows: Optional[int] = None) -> Dict[str, Any]:
    """Run the full pipeline for one dataset and write results to disk."""
    cfg = settings.dataset(name)
    raw = load_raw_dataset(settings, name, nrows=nrows)
    validation = validate_dataset(raw, cfg)
    clean_df, cleaning_log = clean_dataset(raw, cfg, settings.cleaning)
    splits = stratified_split(clean_df, cfg.split, settings.seed)

    out_dir = ensure_dir(settings.processed_dir / name)
    clean_df.to_csv(out_dir / "full_clean.csv", index=False)
    for split_name, part in splits.items():
        part.to_csv(out_dir / f"{split_name}.csv", index=False)

    report = {
        "validation": validation.to_dict(),
        "cleaning": cleaning_log,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "seed": settings.seed,
    }
    save_json(report, out_dir / "cleaning_report.json")
    # Inference must load exactly this config to clean live user text.
    save_json(TextCleaner(settings.cleaning).to_dict(), out_dir / "preprocessing_config.json")
    logger.info("Saved processed '%s' to %s", name, out_dir)
    return {"clean": clean_df, "splits": splits, "report": report, "dir": out_dir}


def load_processed_split(settings: Settings, name: str, split: str) -> pd.DataFrame:
    """Reload a saved split (use this in later phases instead of re-cleaning)."""
    path = settings.processed_dir / name / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run prepare_dataset('{name}') first.")
    return pd.read_csv(path, keep_default_na=False)
