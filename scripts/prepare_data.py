#!/usr/bin/env python3
"""Validate, clean, split and save both datasets, plus EDA tables and figures.

    python scripts/prepare_data.py

Expects datasets/raw/Suicide_Detection.csv and "datasets/raw/Combined Data.csv"
(zip files in datasets/raw/ are extracted automatically).
"""
from __future__ import annotations

import logging
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.settings import load_settings
from src.data.dataset_analyzer import analyze_dataset
from src.preprocessing.preprocessing_pipeline import prepare_dataset
from src.utils.logging_utils import setup_logging
from src.utils.random_seed import set_global_seed

POSITIVE = {"suicide_detection": "suicide", "mental_health_combined": "Suicidal"}
log = logging.getLogger("prepare_data")


def extract_zips(raw_dir: Path, wanted: list) -> None:
    for name in wanted:
        if (raw_dir / name).is_file():
            continue
        for z in sorted(raw_dir.glob("*.zip")):
            with zipfile.ZipFile(z) as zf:
                if name in zf.namelist():
                    zf.extract(name, raw_dir); log.info("Extracted %s from %s", name, z.name); break


def main() -> int:
    settings = load_settings()
    setup_logging(log_file=settings.logs_dir / "prepare_data.log")
    set_global_seed(settings.seed)
    extract_zips(settings.raw_dir, [cfg.file for cfg in settings.datasets.values()])
    for name in settings.datasets:
        result = prepare_dataset(settings, name)
        analyze_dataset(result["clean"], name, settings.figures_dir, settings.tables_dir, POSITIVE[name])
    log.info("Data preparation complete: %s", settings.processed_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
