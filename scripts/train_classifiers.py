#!/usr/bin/env python3
"""Train and evaluate the text classifiers (Module D).

    python scripts/train_classifiers.py                 # baselines + Keras models (needs TensorFlow)
    python scripts/train_classifiers.py --skip-keras    # classical baselines only (no TensorFlow)
    python scripts/train_classifiers.py --quick         # small subsample / 1 epoch smoke test

Tasks
  binary      Dataset A (suicide vs non-suicide). Threshold chosen on VALIDATION (max F1).
              External test: dataset B (Suicidal vs everything else) - a different source/label process.
  multiclass  Dataset B, 7 classes.
Every model step is wrapped so that a failure (e.g. no TensorFlow) is logged and skipped.
All numbers are written to artifacts/evaluation/classification_results.json - nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config.settings import load_settings, load_yaml_config
from src.evaluation import visualization as viz
from src.evaluation.classification_metrics import (binary_metrics, multiclass_metrics, threshold_table, to_binary_proba)
from src.models.baseline_model import LengthOnlyBaseline, TfidfLogRegBaseline
from src.utils.file_utils import save_json
from src.utils.logging_utils import setup_logging
from src.utils.random_seed import set_global_seed

log = logging.getLogger("train_classifiers")
MC_NAMES = ["Normal", "Depression", "Suicidal", "Anxiety", "Bipolar", "Stress", "Personality disorder"]


def load_split(settings, dataset: str):
    d = settings.processed_dir / dataset
    return {s: pd.read_csv(d / f"{s}.csv") for s in ("train", "validation", "test")}


def pick_threshold(y_val, p_val) -> float:
    rows = threshold_table(y_val, p_val, np.round(np.arange(0.05, 0.96, 0.01), 2))
    return float(max(rows, key=lambda r: (round(r["f1"], 6), -abs(r["threshold"] - 0.5)))["threshold"])


def build_models(task, cfg, texts, n_classes, args, seed):
    """Yield (name, kind, builder) - builder returns a fitted-or-ready object lazily."""
    models = [("tfidf_logreg", "sklearn")]
    if task == "binary":
        models.append(("length_only", "sklearn"))
    if not args.skip_keras:
        models += [("bilstm", "keras"), ("transformer", "keras")]
        if cfg["pretrained"].get("enabled") or args.pretrained:
            models.append(("distilbert", "keras"))
    return models


def fit_model(name, task, cfg, tr, va, n_classes, settings, art_dir, args, seed):
    """Train one model; return (wrapper_with_predict_proba, history_or_None, seconds)."""
    t0 = time.time()
    Xtr, ytr = tr["text"].tolist(), tr["label"].to_numpy()
    Xva, yva = va["text"].tolist(), va["label"].to_numpy()
    if name == "tfidf_logreg":
        m = TfidfLogRegBaseline(seed=seed, **{k: cfg["baseline"][k] for k in ("max_features", "min_df", "C")},
                                ngram_range=tuple(cfg["baseline"]["ngram_range"])).fit(Xtr, ytr)
        m.save(art_dir / name); return m, None, time.time() - t0
    if name == "length_only":
        m = LengthOnlyBaseline().fit(Xtr, ytr); m.save(art_dir / name); return m, None, time.time() - t0

    from src.models.keras_common import require_keras
    from src.models.model_registry import KerasClassifierWrapper, train_keras_classifier
    _, keras = require_keras()
    keras.utils.set_random_seed(seed)
    tcfg = dict(cfg["training"])
    if args.quick:
        tcfg["epochs"] = cfg["quick_mode"]["epochs"]
    lr = tcfg["learning_rate"]
    from_logits = False
    if name == "bilstm":
        from src.models.lstm_model import build_lstm_classifier
        model = build_lstm_classifier(Xtr, n_classes, cfg["vectorizer"], cfg["lstm"], lr)
    elif name == "transformer":
        from src.models.transformer_classifier import build_transformer_classifier
        model = build_transformer_classifier(Xtr, n_classes, cfg["vectorizer"], cfg["transformer"], lr)
    elif name == "distilbert":
        from src.models.transformer_classifier import build_keras_hub_classifier
        p = cfg["pretrained"]
        model = build_keras_hub_classifier(n_classes, p["preset"], p["max_len"], p["learning_rate"])
        from_logits = True
        tcfg["epochs"], tcfg["batch_size"] = (1 if args.quick else p["epochs"]), p["batch_size"]
        Xtr, ytr = Xtr[:p["max_train_samples"]], ytr[:p["max_train_samples"]]
    else:
        raise ValueError(name)
    hist = train_keras_classifier(model, Xtr, ytr, Xva, yva, tcfg, art_dir / "_ckpt" / name, n_classes,
                                  use_class_weights=(task == "multiclass"), seed=seed)
    # reload best checkpoint if one was written
    ck = art_dir / "_ckpt" / name / "best.keras"
    if ck.is_file():
        try:
            import src.models.transformer_classifier as tc
            tc._layers()
            model = keras.saving.load_model(ck, compile=False)
        except Exception as exc:  # keep last-epoch weights
            log.warning("Could not reload best checkpoint for %s (%s); using final weights", name, exc)
    w = KerasClassifierWrapper(model, n_classes, from_logits=from_logits, name=name)
    w.save(art_dir / name)
    return w, hist, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-keras", action="store_true")
    ap.add_argument("--pretrained", action="store_true", help="also fine-tune DistilBERT via KerasHub (needs internet)")
    ap.add_argument("--tasks", nargs="+", default=["binary", "multiclass"], choices=["binary", "multiclass"])
    args = ap.parse_args()

    settings = load_settings()
    setup_logging(log_file=settings.logs_dir / "train_classifiers.log")
    set_global_seed(settings.seed)
    mcfg = load_yaml_config("models.yaml")
    cfg = mcfg["classification"]
    art = settings.root / "artifacts"
    eval_dir, fig_dir, tab_dir = art / "evaluation", settings.figures_dir, settings.tables_dir
    results = {"quick_mode": bool(args.quick), "binary": {}, "multiclass": {}}

    # ------------------------------------------------------------ binary
    if "binary" in args.tasks:
        A = load_split(settings, cfg["binary_dataset"])
        B = load_split(settings, cfg["external_test_dataset"])
        if args.quick:
            n = cfg["quick_mode"]["max_train_samples"]
            A["train"] = A["train"].sample(n=min(n, len(A["train"])), random_state=settings.seed)
            A["validation"] = A["validation"].sample(n=min(n // 4, len(A["validation"])), random_state=settings.seed)
        ext = pd.concat([B["validation"], B["test"]], ignore_index=True)
        ext_y = (ext["label_name"] == "Suicidal").astype(int).to_numpy()
        art_dir = art / "models" / "binary"
        curves_roc, curves_pr, rows_cmp, preds = {}, {}, [], {}
        for name, _ in build_models("binary", cfg, None, 2, args, settings.seed):
            log.info("=== binary: %s ===", name)
            try:
                m, hist, secs = fit_model(name, "binary", cfg, A["train"], A["validation"], 2, settings, art_dir, args, settings.seed)
                pv = to_binary_proba(m.predict_proba(A["validation"]["text"].tolist()))
                pt = to_binary_proba(m.predict_proba(A["test"]["text"].tolist()))
                pe = to_binary_proba(m.predict_proba(ext["text"].tolist()))
                yv, yt = A["validation"]["label"].to_numpy(), A["test"]["label"].to_numpy()
                thr = pick_threshold(yv, pv)
                res = {"threshold_from_validation": thr, "train_seconds": round(secs, 1),
                       "validation": binary_metrics(yv, pv, thr), "test": binary_metrics(yt, pt, thr),
                       "test_at_0.5": binary_metrics(yt, pt, 0.5),
                       "external_datasetB_suicidal_vs_rest": binary_metrics(ext_y, pe, thr),
                       "threshold_table_validation": threshold_table(yv, pv)}
                if hist:
                    res["history"] = hist; viz.plot_history(hist, f"{name} training (binary)", fig_dir / f"history_binary_{name}.png")
                results["binary"][name] = res
                curves_roc[name] = {"y_true": yt.tolist(), "p": pt.tolist()}
                curves_pr[name] = curves_roc[name]
                viz.plot_confusion_matrix(res["test"]["confusion_matrix"], ["non-suicide", "suicide"],
                                          f"{name} - test (threshold {thr:.2f})", fig_dir / f"cm_binary_{name}.png")
                viz.plot_reliability(yt, pt, f"{name} calibration (test)", fig_dir / f"reliability_binary_{name}.png")
                rows_cmp.append({"model": name, **{k: res["test"][k] for k in ("f1", "precision", "recall")}, "roc_auc": res["test"].get("roc_auc", 0.0)})
                log.info("%s: val F1=%.4f test F1=%.4f ext(B) F1=%.4f", name, res["validation"]["f1"], res["test"]["f1"],
                         res["external_datasetB_suicidal_vs_rest"]["f1"])
                preds[name] = pt
            except Exception as exc:
                log.error("binary/%s FAILED and was skipped: %s\n%s", name, exc, traceback.format_exc(limit=3))
                results["binary"][name] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            if curves_roc:
                viz.plot_roc_curves(curves_roc, "ROC - binary (test)", fig_dir / "roc_binary.png")
                viz.plot_pr_curves(curves_pr, "Precision-recall - binary (test)", fig_dir / "pr_binary.png")
                viz.plot_model_comparison(rows_cmp, ["f1", "precision", "recall", "roc_auc"], "Binary model comparison (test)", fig_dir / "compare_binary.png")
        except Exception as exc:
            log.warning("binary plots failed: %s", exc)
        # model selection: highest VALIDATION F1 among real models (length-only is a control, never deployed)
        cand = {k: v for k, v in results["binary"].items() if "error" not in v and k != "length_only"}
        if cand:
            best = max(cand, key=lambda k: cand[k]["validation"]["f1"])
            save_json({"model": best, "dir": f"artifacts/models/binary/{best}", "threshold": cand[best]["threshold_from_validation"],
                       "selected_by": "validation F1", "quick_mode": bool(args.quick)}, art / "models" / "best_binary.json")
            results["binary_selected"] = best
            log.info("SELECTED binary model: %s", best)
            if "length_only" in results["binary"] and "error" not in results["binary"]["length_only"]:
                results["length_shortcut_check"] = {
                    "length_only_test_f1": results["binary"]["length_only"]["test"]["f1"],
                    "selected_test_f1": cand[best]["test"]["f1"]}

    # ------------------------------------------------------------ multiclass
    if "multiclass" in args.tasks:
        B = load_split(settings, cfg["multiclass_dataset"])
        if args.quick:
            n = cfg["quick_mode"]["max_train_samples"]
            B["train"] = B["train"].sample(n=min(n, len(B["train"])), random_state=settings.seed)
        art_dir = art / "models" / "multiclass"
        rows_cmp = []
        for name, _ in build_models("multiclass", cfg, None, 7, args, settings.seed):
            log.info("=== multiclass: %s ===", name)
            try:
                m, hist, secs = fit_model(name, "multiclass", cfg, B["train"], B["validation"], 7, settings, art_dir, args, settings.seed)
                pv = m.predict_proba(B["validation"]["text"].tolist()); pt = m.predict_proba(B["test"]["text"].tolist())
                res = {"train_seconds": round(secs, 1),
                       "validation": multiclass_metrics(B["validation"]["label"], pv, MC_NAMES),
                       "test": multiclass_metrics(B["test"]["label"], pt, MC_NAMES)}
                if hist:
                    res["history"] = hist; viz.plot_history(hist, f"{name} training (multiclass)", fig_dir / f"history_multiclass_{name}.png")
                results["multiclass"][name] = res
                viz.plot_confusion_matrix(res["test"]["confusion_matrix"], MC_NAMES, f"{name} - 7-class test",
                                          fig_dir / f"cm_multiclass_{name}.png", normalize=True)
                rows_cmp.append({"model": name, "accuracy": res["test"]["accuracy"], "macro_f1": res["test"]["macro_f1"],
                                 "weighted_f1": res["test"]["weighted_f1"]})
                log.info("%s: test acc=%.4f macroF1=%.4f", name, res["test"]["accuracy"], res["test"]["macro_f1"])
            except Exception as exc:
                log.error("multiclass/%s FAILED and was skipped: %s\n%s", name, exc, traceback.format_exc(limit=3))
                results["multiclass"][name] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            if rows_cmp:
                viz.plot_model_comparison(rows_cmp, ["accuracy", "macro_f1", "weighted_f1"], "7-class comparison (test)", fig_dir / "compare_multiclass.png")
        except Exception as exc:
            log.warning("multiclass plot failed: %s", exc)

    # tidy checkpoint folders (large) and write results
    import shutil
    for t in ("binary", "multiclass"):
        shutil.rmtree(art / "models" / t / "_ckpt", ignore_errors=True)
    save_json(results, eval_dir / "classification_results.json")
    flat = []
    for task in ("binary", "multiclass"):
        for name, r in results[task].items():
            if "error" in r:
                flat.append({"task": task, "model": name, "error": r["error"]}); continue
            row = {"task": task, "model": name, **{f"test_{k}": r["test"].get(k) for k in ("accuracy", "f1", "precision", "recall", "macro_f1", "roc_auc") if k in r["test"]}}
            if task == "binary":
                row["external_B_f1"] = r["external_datasetB_suicidal_vs_rest"]["f1"]
            flat.append(row)
    pd.DataFrame(flat).to_csv(tab_dir / "classification_summary.csv", index=False)
    log.info("Done. Results: %s", eval_dir / "classification_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
