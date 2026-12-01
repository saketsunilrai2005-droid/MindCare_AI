"""Module A - dataset cleaning with a full audit trail.

Every row removed is counted by reason, so the report can state exactly how the
raw dataset became the processed one (important for comparing against the
cleaned size published in the reference paper).

Order of operations matters:
  1. drop null text / null label
  2. clean text (meaning-preserving)
  3. drop texts that are too short after cleaning
  4. drop *conflicting* duplicates (same cleaned text, different labels)
  5. drop exact duplicates, keeping the first
Deduplicating AFTER cleaning prevents near-identical posts leaking across splits.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import pandas as pd

from src.config.settings import CleaningConfig, DatasetConfig
from src.preprocessing.text_cleaner import TextCleaner

logger = logging.getLogger(__name__)

TEXT_COL = "text"          # standardized output column names
LABEL_COL = "label"        # integer-encoded primary task label
LABEL_NAME_COL = "label_name"


def clean_dataset(df: pd.DataFrame, cfg: DatasetConfig,
                  cleaning: CleaningConfig) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return ``(clean_df, log)``.

    ``clean_df`` has standardized columns: ``text``, ``label_name``, ``label``
    (+ ``is_suicidal`` when the dataset defines ``binary_positive_label``).
    """
    log: Dict[str, Any] = {"dataset": cfg.name, "rows_in": len(df), "removed": {}}
    out = df[[cfg.text_column, cfg.label_column]].copy()
    out.columns = [TEXT_COL, LABEL_NAME_COL]

    # 1. nulls
    before = len(out)
    out = out.dropna(subset=[TEXT_COL, LABEL_NAME_COL])
    log["removed"]["null_text_or_label"] = before - len(out)

    # 2. clean text
    cleaner = TextCleaner(cleaning)
    out[TEXT_COL] = cleaner.clean_many(out[TEXT_COL].tolist())

    # 3. too short / empty after cleaning
    before = len(out)
    out = out[out[TEXT_COL].str.len() >= cleaning.min_chars]
    log["removed"]["too_short_after_cleaning"] = before - len(out)

    # 4. conflicting duplicates
    if cleaning.drop_conflicting_duplicates:
        before = len(out)
        n_labels = out.groupby(TEXT_COL)[LABEL_NAME_COL].transform("nunique")
        out = out[n_labels == 1]
        log["removed"]["conflicting_duplicates"] = before - len(out)

    # 5. exact duplicates
    if cleaning.drop_duplicates:
        before = len(out)
        out = out.drop_duplicates(subset=[TEXT_COL], keep="first")
        log["removed"]["exact_duplicates"] = before - len(out)

    out = out.reset_index(drop=True)
    out[LABEL_COL] = out[LABEL_NAME_COL].map(cfg.label_map).astype("int64")
    if out[LABEL_COL].isna().any():  # defensive: validator should have caught this
        raise ValueError(f"Unmapped labels remain in '{cfg.name}'")
    if cfg.binary_positive_label is not None:
        out["is_suicidal"] = (out[LABEL_NAME_COL] == cfg.binary_positive_label).astype("int64")

    log["rows_out"] = len(out)
    log["class_counts_out"] = {str(k): int(v) for k, v in out[LABEL_NAME_COL].value_counts().items()}
    logger.info("Cleaned '%s': %d -> %d rows (removed: %s)",
                cfg.name, log["rows_in"], log["rows_out"], log["removed"])
    return out, log
