#!/usr/bin/env python3
"""Train/compare sentence encoders, tune the relevance threshold, evaluate, save artifacts.

    python scripts/train_chatbot.py [--skip-keras] [--quick]

Outputs
  artifacts/embeddings/<encoder>/                 saved encoders
  artifacts/embeddings/best_encoder.json          the encoder the app will use
  artifacts/evaluation/chatbot_threshold.json     tuned threshold (validation set)
  artifacts/evaluation/chatbot_evaluation.json    validation/test metrics for every encoder
  reports/figures/chatbot_*.png                   threshold sweeps and comparison
Encoders are compared on the VALIDATION set only; the test set is evaluated once at the end.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.chatbot.embedding_generator import LsaEncoder, TfidfEncoder
from src.chatbot.knowledge_base import KnowledgeBase, load_out_of_domain
from src.chatbot.response_retriever import ResponseRetriever
from src.config.settings import load_settings, load_yaml_config
from src.evaluation.chatbot_evaluation import evaluate_retriever
from src.evaluation.threshold_analysis import collect_scores, select_threshold, sweep_thresholds
from src.evaluation.visualization import plot_model_comparison, plot_threshold_sweep
from src.utils.file_utils import ensure_dir, save_json
from src.utils.logging_utils import setup_logging
from src.utils.random_seed import set_global_seed

log = logging.getLogger("train_chatbot")


def load_dataset_b_texts(settings, max_texts: int, seed: int):
    path = settings.processed_dir / "mental_health_combined" / "train.csv"
    if not path.is_file():
        log.warning("Processed dataset B not found (%s); run scripts/prepare_data.py. Continuing without it.", path)
        return [], []
    df = pd.read_csv(path, keep_default_na=False)
    if len(df) > max_texts:
        per = max_texts // df["label_name"].nunique()
        parts = [df[df["label_name"] == lab].sample(min(int((df["label_name"] == lab).sum()), per), random_state=seed)
                 for lab in sorted(df["label_name"].unique())]
        df = pd.concat(parts, ignore_index=True)
    texts = [" ".join(str(t).split()[:60]) for t in df["text"]]
    return texts, df["label_name"].tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-keras", action="store_true", help="only train the scikit-learn encoders")
    ap.add_argument("--quick", action="store_true", help="few epochs for the Keras encoder (smoke test)")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    settings = load_settings(args.root)
    mcfg = load_yaml_config("models.yaml", args.root)
    ccfg = mcfg["chatbot"]
    setup_logging()
    set_global_seed(mcfg["seed"])
    root = settings.root
    kb = KnowledgeBase.load(root / "datasets/conversational/knowledge_base.json")
    ood = load_out_of_domain(root / "datasets/conversational/out_of_domain.json")
    emb_dir, eval_dir = ensure_dir(root / "artifacts/embeddings"), ensure_dir(root / "artifacts/evaluation")
    fig_dir = ensure_dir(settings.figures_dir)

    train_pairs = kb.prompt_pairs("train")
    train_texts, train_groups = [p for p, _ in train_pairs], [i for _, i in train_pairs]
    beta = ccfg["retrieval"]["threshold_beta"]

    # ---------------- fit encoders
    encoders = {}
    t0 = time.time()
    if "tfidf" in ccfg["encoders"]:
        encoders["tfidf"] = TfidfEncoder(ccfg["tfidf"]["char_ngram_range"], ccfg["tfidf"]["word_ngram_range"]).fit(train_texts)
    if "lsa" in ccfg["encoders"]:
        b_texts, _ = ([], [])
        if ccfg["lsa"]["fit_on_dataset_b"]:
            b_texts, _ = load_dataset_b_texts(settings, ccfg["lsa"]["max_dataset_b_texts"], mcfg["seed"])
        encoders["lsa"] = LsaEncoder(ccfg["lsa"]["n_components"]).fit(train_texts + b_texts)
    if "keras_siamese" in ccfg["encoders"] and not args.skip_keras:
        try:
            from src.models.sentence_encoder import KerasSiameseEncoder
            kcfg = ccfg["keras_siamese"]
            extra_t, extra_g = ([], [])
            if kcfg["use_dataset_b"]:
                extra_t, extra_g = load_dataset_b_texts(settings, kcfg["dataset_b_samples"], mcfg["seed"])
            enc = KerasSiameseEncoder(kcfg, seed=mcfg["seed"])
            enc.fit(train_texts, train_groups, extra_texts=extra_t or None, extra_groups=extra_g or None,
                    epochs=4 if args.quick else None)
            encoders["keras_siamese"] = enc
        except Exception as exc:  # noqa: BLE001 - keep the pipeline alive; the failure is logged and reported
            log.error("Keras sentence encoder failed and is skipped: %s", exc, exc_info=True)
    if "keras_hub_bert" in ccfg["encoders"] and not args.skip_keras:
        try:
            from src.models.sentence_encoder import KerasHubBertEncoder
            hub = ccfg["keras_hub_bert"]
            encoders["keras_hub_bert"] = KerasHubBertEncoder(hub["preset"], hub["max_len"]).fit(train_texts)
        except Exception as exc:  # noqa: BLE001
            log.error("KerasHub BERT encoder failed and is skipped: %s", exc, exc_info=True)
    log.info("Fitted %s in %.1fs", list(encoders), time.time() - t0)

    # ---------------- compare on validation, tune threshold per encoder
    results, sweeps = {}, {}
    for name, enc in encoders.items():
        enc.save(emb_dir / name)
        # 1) emotion-bonus weight: highest validation top-1 (ties -> smaller bonus)
        bonus_grid = ccfg["retrieval"].get("emotion_bonus_grid", [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
        bonus_scores = {}
        for b in bonus_grid:
            r_b = ResponseRetriever(kb, enc, threshold=0.5, emotion_bonus=b, splits=("train",))
            bonus_scores[b] = evaluate_retriever(r_b, kb, "validation", ood["validation"], 0.5)["top1_accuracy"]
        bonus = max(bonus_grid, key=lambda b: (round(bonus_scores[b], 6), -b))
        # 2) relevance threshold with that bonus
        retr = ResponseRetriever(kb, enc, threshold=ccfg["retrieval"]["default_threshold"], emotion_bonus=bonus, splits=("train",))
        scores = collect_scores(retr, kb, "validation", ood["validation"])
        rows = sweep_thresholds(scores, beta)
        best = select_threshold(rows, beta)
        sweeps[name] = rows
        val = evaluate_retriever(retr, kb, "validation", ood["validation"], best["threshold"])
        results[name] = {"threshold": best["threshold"], "emotion_bonus": bonus, "bonus_validation_top1": {str(k): v for k, v in bonus_scores.items()},
                         "validation_fbeta": best[f"f{beta}"], "validation": val}
        plot_threshold_sweep(rows, best["threshold"], f"{name}: threshold sweep (validation)", fig_dir / f"chatbot_threshold_{name}.png", f"f{beta}")
        log.info("%s: threshold=%.2f F%s=%.3f val top1=%.3f", name, best["threshold"], beta, best[f"f{beta}"], val["top1_accuracy"])

    if not results:
        log.error("No encoder could be trained."); return 1
    winner = max(results, key=lambda n: results[n]["validation_fbeta"])
    thr, bonus_w = results[winner]["threshold"], results[winner]["emotion_bonus"]

    # ---------------- one-time test evaluation (all encoders reported, winner highlighted)
    for name, enc in encoders.items():
        retr = ResponseRetriever(kb, enc, threshold=results[name]["threshold"], emotion_bonus=results[name]["emotion_bonus"], splits=("train",))
        results[name]["test"] = evaluate_retriever(retr, kb, "test", ood["test"], results[name]["threshold"])

    plot_model_comparison(
        [{"model": n, "val_F0.5": r["validation_fbeta"], "test_top1": r["test"]["top1_accuracy"],
          "test_precision_accepted": r["test"]["precision_of_accepted"] or 0, "test_OOD_rejection": r["test"]["ood_correct_rejection_rate"] or 0}
         for n, r in results.items()],
        ["val_F0.5", "test_top1", "test_precision_accepted", "test_OOD_rejection"], "Sentence encoders compared", fig_dir / "chatbot_encoder_comparison.png")

    save_json({"selected_encoder": winner, "selection_rule": f"highest validation F{beta} of (in-domain correct) vs (wrong or out-of-domain)",
               "beta": beta, "results": results,
               "note": "Authored knowledge base: test numbers describe performance on authored paraphrases and OOD messages, not on real users."},
              eval_dir / "chatbot_evaluation.json")
    save_json({"encoder": winner, "threshold": thr, "emotion_bonus": bonus_w, "beta": beta, "validation_fbeta": results[winner]["validation_fbeta"]},
              eval_dir / "chatbot_threshold.json")
    save_json({"name": winner, "dir": f"artifacts/embeddings/{winner}", "threshold": thr, "emotion_bonus": bonus_w}, emb_dir / "best_encoder.json")
    for name, rows in sweeps.items():
        pd.DataFrame(rows).to_csv(ensure_dir(settings.tables_dir) / f"chatbot_threshold_sweep_{name}.csv", index=False)
    log.info("SELECTED encoder=%s threshold=%.2f emotion_bonus=%.2f", winner, thr, bonus_w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
