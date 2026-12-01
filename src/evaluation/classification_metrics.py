"""Classification metrics (Module D evaluation).

Binary and multiclass metrics computed from real predictions only; nothing here fabricates
numbers. Includes calibration (ECE, Brier) and a recall/precision threshold table, because for
screening-style tasks false negatives matter but recall must not be optimised blindly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_fscore_support, roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, p_pos: np.ndarray, n_bins: int = 10) -> float:
    """ECE for a binary positive-class probability: weighted gap between confidence and accuracy per bin."""
    y_true, p_pos = np.asarray(y_true), np.asarray(p_pos)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p_pos >= lo) & ((p_pos < hi) if hi < 1.0 else (p_pos <= hi))
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - p_pos[mask].mean())
    return float(ece)


def binary_metrics(y_true: Sequence[int], p_pos: Sequence[float], threshold: float = 0.5) -> Dict[str, Any]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_pos, dtype=float)
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out: Dict[str, Any] = {
        "n": int(len(y)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)), "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "ece": expected_calibration_error(y, p), "brier": float(brier_score_loss(y, p)),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    return out


def multiclass_metrics(y_true: Sequence[int], proba: np.ndarray, class_names: Sequence[str]) -> Dict[str, Any]:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = proba.argmax(axis=1)
    labels = list(range(len(class_names)))
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out: Dict[str, Any] = {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "macro_precision": float(np.mean(prec)), "macro_recall": float(np.mean(rec)),
        "per_class": {class_names[i]: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(), "class_names": list(class_names),
    }
    try:
        out["roc_auc_ovr_macro"] = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        out["roc_auc_ovr_macro"] = None
    return out


def threshold_table(y_true: Sequence[int], p_pos: Sequence[float], thresholds: Optional[Sequence[float]] = None) -> List[Dict[str, float]]:
    """Precision / recall / F1 / false-positive rate across decision thresholds (binary)."""
    y = np.asarray(y_true).astype(int); p = np.asarray(p_pos, dtype=float)
    thresholds = np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds
    rows = []
    for th in thresholds:
        pred = (p >= th).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"threshold": float(th), "precision": prec, "recall": rec, "f1": f1, "fpr": fp / (fp + tn) if fp + tn else 0.0})
    return rows


def to_binary_proba(proba: np.ndarray) -> np.ndarray:
    """Positive-class probability from either an (n,) vector or an (n, 2) matrix."""
    a = np.asarray(proba, dtype=float)
    return a if a.ndim == 1 else a[:, 1]
