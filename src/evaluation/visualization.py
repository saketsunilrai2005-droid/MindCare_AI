"""Plots for the report (Module evaluation). Every function saves a PNG and returns its path."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.utils.file_utils import ensure_dir


def _save(fig, path: Path) -> Path:
    ensure_dir(Path(path).parent)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return Path(path)


def plot_confusion_matrix(cm: Sequence[Sequence[int]], labels: Sequence[str], title: str, path: Path, normalize: bool = False) -> Path:
    arr = np.array(cm, dtype=float)
    if normalize:
        arr = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * len(labels) + 3), max(4, 0.8 * len(labels) + 2.5)))
    sns.heatmap(arr, annot=True, fmt=".2f" if normalize else ".0f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, path)


def plot_roc_curves(curves: Dict[str, Dict[str, Sequence[float]]], title: str, path: Path) -> Path:
    """``curves[name] = {"y_true": [...], "p": [...]}``"""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, d in curves.items():
        fpr, tpr, _ = roc_curve(d["y_true"], d["p"]); ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title); ax.legend()
    return _save(fig, path)


def plot_pr_curves(curves: Dict[str, Dict[str, Sequence[float]]], title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, d in curves.items():
        p, r, _ = precision_recall_curve(d["y_true"], d["p"]); ax.plot(r, p, label=name)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title); ax.legend()
    return _save(fig, path)


def plot_reliability(y_true: Sequence[int], p_pos: Sequence[float], title: str, path: Path, n_bins: int = 10) -> Path:
    y, p = np.asarray(y_true), np.asarray(p_pos)
    bins = np.linspace(0, 1, n_bins + 1); xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            xs.append(p[m].mean()); ys.append(y[m].mean())
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=1); ax.plot(xs, ys, "o-")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive rate"); ax.set_title(title)
    return _save(fig, path)


def plot_history(history: Dict[str, List[float]], title: str, path: Path) -> Path:
    keys = [k for k in history if not k.startswith("val_") and k != "learning_rate" and k != "lr"]
    fig, axes = plt.subplots(1, max(1, len(keys)), figsize=(5 * max(1, len(keys)), 4))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        ax.plot(history[k], label="train")
        if f"val_{k}" in history:
            ax.plot(history[f"val_{k}"], label="validation")
        ax.set_title(k); ax.set_xlabel("epoch"); ax.legend()
    fig.suptitle(title)
    return _save(fig, path)


def plot_model_comparison(rows: List[Dict[str, Any]], metric_keys: Sequence[str], title: str, path: Path) -> Path:
    """``rows`` = [{"model": name, metric: value, ...}]"""
    names = [r["model"] for r in rows]; x = np.arange(len(names)); w = 0.8 / max(1, len(metric_keys))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(names) + 2), 4.5))
    for i, k in enumerate(metric_keys):
        ax.bar(x + i * w, [r.get(k, 0) or 0 for r in rows], w, label=k)
    ax.set_xticks(x + w * (len(metric_keys) - 1) / 2); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05); ax.set_title(title); ax.legend()
    return _save(fig, path)


def plot_threshold_sweep(rows: List[Dict[str, float]], chosen: float, title: str, path: Path, fbeta_key: str = "f0.5") -> Path:
    th = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(th, [r["precision"] for r in rows], label="precision"); ax.plot(th, [r["recall"] for r in rows], label="recall")
    ax.plot(th, [r[fbeta_key] for r in rows], label=fbeta_key, lw=2)
    ax.plot(th, [r["ood_false_accept_rate"] for r in rows], "--", label="OOD false-accept rate")
    ax.axvline(chosen, color="k", ls=":", label=f"chosen = {chosen:.2f}")
    ax.set_xlabel("similarity threshold"); ax.set_title(title); ax.legend()
    return _save(fig, path)
