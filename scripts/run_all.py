#!/usr/bin/env python3
"""Run the whole pipeline end to end:  python scripts/run_all.py [--quick] [--skip-keras] [--skip-data]

Steps: prepare data -> train classifiers -> train chatbot encoders -> evaluate safety -> pytest -> build report.
A failing step is reported and the pipeline continues, so one missing optional dependency never blocks the rest.
--quick      small subsample / 1 epoch (smoke test, a few minutes)
--skip-keras no TensorFlow models (sklearn baselines, TF-IDF/LSA retrieval only)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name, cmd):
    print(f"\n{'=' * 70}\n>>> {name}\n{'=' * 70}", flush=True)
    t0 = time.time()
    code = subprocess.call([sys.executable, *cmd], cwd=ROOT)
    return name, code, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-keras", action="store_true")
    ap.add_argument("--skip-data", action="store_true", help="reuse datasets/processed")
    a = ap.parse_args()
    extra = (["--quick"] if a.quick else []) + (["--skip-keras"] if a.skip_keras else [])
    steps = []
    if not a.skip_data:
        steps.append(("prepare data", ["scripts/prepare_data.py"]))
    steps += [("train classifiers", ["scripts/train_classifiers.py", *extra]),
              ("train chatbot encoders", ["scripts/train_chatbot.py", *extra]),
              ("evaluate safety layer", ["scripts/evaluate_safety.py"]),
              ("unit tests", ["-m", "pytest", "-q"]),
              ("build report", ["scripts/build_report.py"])]
    results = [run(n, c) for n, c in steps]
    print("\nSUMMARY")
    for n, code, secs in results:
        print(f"  {'OK  ' if code == 0 else 'FAIL'} {n:28s} {secs:7.0f}s")
    print("\nStart the app with:  python app.py")
    return 0 if all(c == 0 for _, c, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
