"""Central configuration loader for MindCare AI.

Reads ``configs/data.yaml`` into typed, immutable dataclasses so that no other
module needs hard-coded paths or magic numbers.

The project root is resolved in this order:
1. an explicit ``root`` argument,
2. the ``MINDCARE_ROOT`` environment variable (useful in Colab / Drive),
3. two directories above this file (``MindCare_AI/``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

DEFAULT_CONFIG_NAME = "data.yaml"


class ConfigError(ValueError):
    """Raised when the configuration file is missing or malformed."""


@dataclass(frozen=True)
class SplitConfig:
    train: float
    validation: float
    test: float

    def __post_init__(self) -> None:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-6:
            raise ConfigError(f"Split fractions must sum to 1.0, got {total:.4f}")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    file: str
    text_column: str
    label_column: str
    expected_labels: List[str]
    label_map: Dict[str, int]
    split: SplitConfig
    role: str = "primary"
    drop_columns: List[str] = field(default_factory=list)
    binary_positive_label: Optional[str] = None


@dataclass(frozen=True)
class CleaningConfig:
    unescape_html: bool = True
    remove_zero_width: bool = True
    url_replacement: str = "url"
    lowercase: bool = False
    collapse_whitespace: bool = True
    min_chars: int = 3
    drop_conflicting_duplicates: bool = True
    drop_duplicates: bool = True


@dataclass(frozen=True)
class Settings:
    root: Path
    seed: int
    raw_dir: Path
    processed_dir: Path
    figures_dir: Path
    tables_dir: Path
    logs_dir: Path
    datasets: Dict[str, DatasetConfig]
    cleaning: CleaningConfig

    def dataset(self, name: str) -> DatasetConfig:
        try:
            return self.datasets[name]
        except KeyError as exc:
            raise ConfigError(
                f"Unknown dataset '{name}'. Available: {sorted(self.datasets)}"
            ) from exc


def resolve_root(root: Optional[os.PathLike] = None) -> Path:
    if root is not None:
        return Path(root).resolve()
    env = os.environ.get("MINDCARE_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def load_settings(root: Optional[os.PathLike] = None,
                  config_name: str = DEFAULT_CONFIG_NAME) -> Settings:
    """Load and validate the project configuration."""
    root_path = resolve_root(root)
    cfg_path = root_path / "configs" / config_name
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file is empty or not a mapping: {cfg_path}")

    try:
        paths = raw["paths"]
        datasets = {
            name: DatasetConfig(
                name=name,
                file=spec["file"],
                text_column=spec["text_column"],
                label_column=spec["label_column"],
                expected_labels=list(spec["expected_labels"]),
                label_map=dict(spec["label_map"]),
                split=SplitConfig(**spec["split"]),
                role=spec.get("role", "primary"),
                drop_columns=list(spec.get("drop_columns", [])),
                binary_positive_label=spec.get("binary_positive_label"),
            )
            for name, spec in raw["datasets"].items()
        }
        cleaning = CleaningConfig(**raw.get("cleaning", {}))
        seed = int(raw["project"]["seed"])
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"Malformed configuration in {cfg_path}: {exc}") from exc

    for ds in datasets.values():
        missing = set(ds.expected_labels) - set(ds.label_map)
        if missing:
            raise ConfigError(f"Dataset '{ds.name}': labels without mapping: {sorted(missing)}")

    return Settings(
        root=root_path,
        seed=seed,
        raw_dir=root_path / paths["raw_dir"],
        processed_dir=root_path / paths["processed_dir"],
        figures_dir=root_path / paths["figures_dir"],
        tables_dir=root_path / paths["tables_dir"],
        logs_dir=root_path / paths["logs_dir"],
        datasets=datasets,
        cleaning=cleaning,
    )


def load_yaml_config(name: str, root: Optional[os.PathLike] = None) -> dict:
    """Load any ``configs/<name>`` YAML file as a plain dict (models.yaml, safety.yaml, app.yaml)."""
    cfg_path = resolve_root(root) / "configs" / name
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"Config file is empty or not a mapping: {cfg_path}")
    return data
