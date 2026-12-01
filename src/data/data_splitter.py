"""Module A - stratified train / validation / test splitting.

Leakage control: the cleaner already removed exact duplicates, so identical
texts cannot land in different splits. The datasets contain no user IDs, so a
user-level split is impossible; this limitation is documented in the report.
"""
from __future__ import annotations

import logging
from typing import Dict

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.settings import SplitConfig
from src.data.data_cleaner import LABEL_COL

logger = logging.getLogger(__name__)


def stratified_split(df: pd.DataFrame, split: SplitConfig, seed: int,
                     label_col: str = LABEL_COL) -> Dict[str, pd.DataFrame]:
    """Split into ``train`` / ``validation`` / ``test`` with stratification.

    Raises ValueError if any class is too small to be present in every split.
    """
    counts = df[label_col].value_counts()
    min_needed = 3  # at least one sample per split
    too_small = counts[counts < min_needed]
    if not too_small.empty:
        raise ValueError(f"Classes too small to stratify: {too_small.to_dict()}")

    holdout = split.validation + split.test
    train_df, rest_df = train_test_split(
        df, test_size=holdout, stratify=df[label_col], random_state=seed)
    test_share = split.test / holdout
    val_df, test_df = train_test_split(
        rest_df, test_size=test_share, stratify=rest_df[label_col], random_state=seed)

    parts = {
        "train": train_df.reset_index(drop=True),
        "validation": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }
    for name, part in parts.items():
        logger.info("Split %-10s %7d rows", name, len(part))
    return parts
