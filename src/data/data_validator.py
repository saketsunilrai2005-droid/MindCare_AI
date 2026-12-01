"""Module A - dataset validation.

Checks that a loaded DataFrame really matches the configuration (columns,
label values) and reports data-quality issues (nulls, empties, duplicates,
conflicting labels). Structural problems raise ``DatasetValidationError``;
quality problems are *reported* and handled later by the cleaner.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import pandas as pd

from src.config.settings import DatasetConfig

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """Raised when a dataset does not match its configured structure."""


@dataclass
class ValidationReport:
    dataset: str
    n_rows: int
    columns: List[str]
    null_text: int
    null_label: int
    empty_text: int
    duplicate_texts: int
    conflicting_label_texts: int
    unexpected_labels: List[str]
    class_counts: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_dataset(df: pd.DataFrame, cfg: DatasetConfig) -> ValidationReport:
    """Validate ``df`` against ``cfg`` and return a quality report."""
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError(f"Expected a DataFrame, got {type(df).__name__}")
    if df.empty:
        raise DatasetValidationError(f"Dataset '{cfg.name}' is empty")

    missing_cols = [c for c in (cfg.text_column, cfg.label_column) if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Dataset '{cfg.name}' is missing configured columns {missing_cols}. "
            f"Found columns: {list(df.columns)}. Update configs/data.yaml after inspecting the file."
        )

    text = df[cfg.text_column]
    label = df[cfg.label_column]

    observed = set(label.dropna().astype(str).unique())
    unexpected = sorted(observed - set(cfg.expected_labels))
    if unexpected:
        raise DatasetValidationError(
            f"Dataset '{cfg.name}' has unexpected label values {unexpected}. "
            f"Expected {cfg.expected_labels}. Never assume the label encoding."
        )

    text_str = text.dropna().astype(str)
    valid = df.dropna(subset=[cfg.text_column, cfg.label_column])
    dup_mask = valid[cfg.text_column].duplicated(keep=False)
    conflicts = 0
    if dup_mask.any():
        per_text = valid[dup_mask].groupby(cfg.text_column)[cfg.label_column].nunique()
        conflicts = int((per_text > 1).sum())

    report = ValidationReport(
        dataset=cfg.name,
        n_rows=len(df),
        columns=list(df.columns),
        null_text=int(text.isna().sum()),
        null_label=int(label.isna().sum()),
        empty_text=int((text_str.str.strip() == "").sum()),
        duplicate_texts=int(valid[cfg.text_column].duplicated().sum()),
        conflicting_label_texts=conflicts,
        unexpected_labels=unexpected,
        class_counts={str(k): int(v) for k, v in label.value_counts().items()},
    )
    logger.info("Validated '%s': %d rows, %d null texts, %d duplicate texts, %d conflicting",
                cfg.name, report.n_rows, report.null_text, report.duplicate_texts,
                report.conflicting_label_texts)
    return report
