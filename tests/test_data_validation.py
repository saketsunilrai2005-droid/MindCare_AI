"""Unit tests for settings loading, dataset loading and validation."""
from pathlib import Path

import pandas as pd
import pytest

from src.config.settings import ConfigError, DatasetConfig, SplitConfig, load_settings
from src.data.data_loader import DatasetLoadError, load_raw_dataset
from src.data.data_validator import DatasetValidationError, validate_dataset

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return DatasetConfig(name="toy", file="toy.csv", text_column="t", label_column="l",
                         expected_labels=["a", "b"], label_map={"a": 0, "b": 1},
                         split=SplitConfig(0.7, 0.15, 0.15), drop_columns=["idx"])


def test_real_config_loads_and_is_consistent():
    s = load_settings(ROOT)
    assert set(s.datasets) == {"suicide_detection", "mental_health_combined"}
    assert s.datasets["suicide_detection"].label_map == {"non-suicide": 0, "suicide": 1}
    assert len(s.datasets["mental_health_combined"].label_map) == 7
    assert s.seed == 42


def test_missing_config_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_settings(tmp_path)


def test_validator_reports_quality_issues():
    df = pd.DataFrame({"t": ["x y", "x y", None, " ", "z z"], "l": ["a", "b", "a", "a", "b"]})
    rep = validate_dataset(df, _cfg())
    assert rep.n_rows == 5 and rep.null_text == 1 and rep.empty_text == 1
    assert rep.duplicate_texts == 1 and rep.conflicting_label_texts == 1


def test_validator_rejects_missing_columns():
    with pytest.raises(DatasetValidationError, match="missing configured columns"):
        validate_dataset(pd.DataFrame({"text": ["a"], "l": ["a"]}), _cfg())


def test_validator_rejects_unexpected_labels():
    with pytest.raises(DatasetValidationError, match="unexpected label"):
        validate_dataset(pd.DataFrame({"t": ["a b"], "l": ["zzz"]}), _cfg())


@pytest.mark.parametrize("bad", [pd.DataFrame(), None, "not a frame", [1, 2]])
def test_validator_rejects_empty_or_invalid_input(bad):
    with pytest.raises(DatasetValidationError):
        validate_dataset(bad, _cfg())


def test_loader_missing_file_gives_helpful_error(tmp_path):
    s = load_settings(ROOT)
    s = type(s)(**{**s.__dict__, "raw_dir": tmp_path})
    with pytest.raises(DatasetLoadError, match="not found"):
        load_raw_dataset(s, "suicide_detection")


def test_loader_drops_configured_index_column(tmp_path):
    pd.DataFrame({"Unnamed: 0": [0, 1], "text": ["a b", "c d"], "class": ["suicide", "non-suicide"]}
                 ).to_csv(tmp_path / "Suicide_Detection.csv", index=False)
    s = load_settings(ROOT)
    s = type(s)(**{**s.__dict__, "raw_dir": tmp_path})
    df = load_raw_dataset(s, "suicide_detection")
    assert list(df.columns) == ["text", "class"]
