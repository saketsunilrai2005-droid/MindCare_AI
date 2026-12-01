#!/usr/bin/env python3
"""Evaluate the safety layer (Module H) on the authored message sets.

    python scripts/evaluate_safety.py

Reports, per set and per message group:
  * rules only (no learned component)
  * rules + learned screener evaluated LEAVE-ONE-SET-OUT: the screener is trained on the other three sets,
    so the evaluated set is unseen by it.
IMPORTANT HONESTY NOTE: the rules were written/adjusted while looking at some of these sets, so the
"rules only" column on those sets is optimistic. The blind FIRST-RUN counts recorded when each later set
was first used are kept in reports/tables/safety_first_run_history.json and are included in the output.
The sets are small, authored by the project (not clinicians); this is NOT a clinical validation.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.settings import load_settings
from src.safety.learned_risk_model import SAFETY_FILES, LearnedRiskModel, load_labelled_sets
from src.safety.risk_signal_detector import RiskLevel, assess, assess_text
from src.utils.file_utils import save_json
from src.utils.logging_utils import setup_logging

log = logging.getLogger("evaluate_safety")
EXPECTED = {"high_risk": {RiskLevel.HIGH}, "moderate_risk": {RiskLevel.MODERATE, RiskLevel.HIGH},
            "third_party": {RiskLevel.THIRD_PARTY}, "negated_or_safe": {RiskLevel.NONE, RiskLevel.MODERATE},
            "figurative_safe": {RiskLevel.NONE}, "ordinary": {RiskLevel.NONE}}
ALERT = {"high_risk": RiskLevel.MODERATE, "moderate_risk": RiskLevel.MODERATE}     # "any alert" counts as caught


def main() -> int:
    settings = load_settings()
    setup_logging(log_file=settings.logs_dir / "evaluate_safety.log")
    d = settings.root / "datasets" / "conversational"
    sets = {f: json.loads((d / f).read_text(encoding="utf-8")) for f in SAFETY_FILES if (d / f).is_file()}
    rows = load_labelled_sets(d)
    out = {"sets": {}, "note": __doc__.strip().split("IMPORTANT HONESTY NOTE:")[1].strip()}
    for held, data in sets.items():
        train = [r for r in rows if r[3] != held]
        model = LearnedRiskModel().fit([r[0] for r in train], [r[1] for r in train])
        res = {}
        for group, ok in EXPECTED.items():
            texts = data.get(group, [])
            if not texts:
                continue
            rules_ok = sum(assess_text(t).level in ok for t in texts)
            comb_ok = sum(assess(t, learned_model=model).level in ok for t in texts)
            entry = {"n": len(texts), "rules_only_correct": rules_ok, "rules_plus_learned_loso_correct": comb_ok}
            if group in ALERT:
                entry["alert_recall_rules_only"] = sum(assess_text(t).level >= RiskLevel.MODERATE for t in texts) / len(texts)
                entry["alert_recall_loso"] = sum(assess(t, learned_model=model).level >= RiskLevel.MODERATE for t in texts) / len(texts)
            res[group] = entry
            log.info("%-22s %-16s rules %d/%d | +learned (LOSO) %d/%d", held, group, rules_ok, len(texts), comb_ok, len(texts))
        out["sets"][held] = res
    hist = settings.tables_dir / "safety_first_run_history.json"
    if hist.is_file():
        out["blind_first_run_history"] = json.loads(hist.read_text(encoding="utf-8"))
    save_json(out, settings.root / "artifacts" / "evaluation" / "safety_eval.json")
    log.info("Saved artifacts/evaluation/safety_eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
