"""Module A - exploratory data analysis (EDA).

Produces numeric tables and figures. Includes a *shortcut check*: how well does
raw text length alone separate the classes? If length alone separates classes
well, a high model accuracy may partly reflect writing style rather than
mental-health content, and the report must say so.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # headless-safe; notebooks still display via plt.show()
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score

from src.data.data_cleaner import LABEL_NAME_COL, TEXT_COL
from src.utils.file_utils import ensure_dir

logger = logging.getLogger(__name__)


def add_length_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_chars"] = out[TEXT_COL].str.len()
    out["n_words"] = out[TEXT_COL].str.split().str.len()
    return out


def length_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class descriptive statistics of text length (characters and words)."""
    feats = add_length_features(df)
    return (feats.groupby(LABEL_NAME_COL)[["n_chars", "n_words"]]
            .describe().round(1))


def length_shortcut_auc(df: pd.DataFrame, positive_label: str) -> float:
    """ROC-AUC of character length alone for positive-vs-rest.

    0.5 = length carries no information; values near 1.0 mean length alone is a
    strong shortcut. Reported as a data-quality diagnostic, not a model result.
    """
    feats = add_length_features(df)
    y = (feats[LABEL_NAME_COL] == positive_label).astype(int)
    if y.nunique() < 2:
        raise ValueError("Need both classes to compute AUC")
    return float(roc_auc_score(y, feats["n_chars"]))


def plot_class_distribution(df: pd.DataFrame, title: str, path: Path) -> Path:
    ensure_dir(Path(path).parent)
    counts = df[LABEL_NAME_COL].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=counts.values, y=counts.index, ax=ax, color="#4C72B0")
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9)
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def plot_length_distribution(df: pd.DataFrame, title: str, path: Path,
                             clip_words: int = 600) -> Path:
    """Histogram of word counts per class (clipped for readability)."""
    ensure_dir(Path(path).parent)
    feats = add_length_features(df)
    feats["n_words_clipped"] = feats["n_words"].clip(upper=clip_words)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(data=feats, x="n_words_clipped", hue=LABEL_NAME_COL,
                 bins=60, element="step", stat="density", common_norm=False, ax=ax)
    ax.set_xlabel(f"Words per text (clipped at {clip_words})")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def analyze_dataset(df: pd.DataFrame, name: str, figures_dir: Path, tables_dir: Path,
                    positive_label: Optional[str] = None) -> Dict[str, object]:
    """Run the full EDA for one cleaned dataset and save tables/figures."""
    ensure_dir(figures_dir)
    ensure_dir(tables_dir)

    summary = length_summary(df)
    summary.to_csv(Path(tables_dir) / f"{name}_length_summary.csv")
    class_table = df[LABEL_NAME_COL].value_counts().rename("count").to_frame()
    class_table["share"] = (class_table["count"] / class_table["count"].sum()).round(4)
    class_table.to_csv(Path(tables_dir) / f"{name}_class_distribution.csv")

    figs = [
        plot_class_distribution(df, f"{name}: class distribution",
                                Path(figures_dir) / f"{name}_class_distribution.png"),
        plot_length_distribution(df, f"{name}: text length by class",
                                 Path(figures_dir) / f"{name}_length_distribution.png"),
    ]
    result: Dict[str, object] = {"length_summary": summary,
                                 "class_distribution": class_table,
                                 "figures": [str(f) for f in figs]}
    if positive_label is not None:
        result["length_only_auc"] = length_shortcut_auc(df, positive_label)
        logger.info("%s: length-only AUC for '%s' vs rest = %.3f",
                    name, positive_label, result["length_only_auc"])
    return result
