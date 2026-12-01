"""Unit tests for text cleaning, dataset cleaning and splitting.

Fixtures here are tiny hand-written examples that test *logic only*; they are
never used as experimental evidence.
"""
import pandas as pd
import pytest

from src.config.settings import CleaningConfig, DatasetConfig, SplitConfig
from src.data.data_cleaner import clean_dataset
from src.data.data_splitter import stratified_split
from src.preprocessing.text_cleaner import TextCleaner


@pytest.fixture()
def cleaner():
    return TextCleaner(CleaningConfig())


# ---------- TextCleaner ----------
def test_negation_is_preserved(cleaner):
    assert cleaner.clean("I do not feel anxious") == "I do not feel anxious"


def test_stopwords_case_and_expressive_punctuation_kept(cleaner):
    text = "I am SO tired!!! Why can't I sleep?"
    assert cleaner.clean(text) == text


def test_urls_replaced_with_placeholder(cleaner):
    out = cleaner.clean("see https://example.com/a?b=1 and www.test.org now")
    assert "http" not in out and "www" not in out
    assert out.count("url") == 2


def test_html_entities_and_zero_width_removed(cleaner):
    assert cleaner.clean("fish &amp; chips&#x200B; ok") == "fish & chips ok"
    assert cleaner.clean("double &amp;amp; escaped") == "double & escaped"


def test_whitespace_collapsed(cleaner):
    assert cleaner.clean("  a \n\n b\t c  ") == "a b c"


@pytest.mark.parametrize("bad", [None, 123, 4.5, [], float("nan")])
def test_invalid_input_returns_empty_string(cleaner, bad):
    assert cleaner.clean(bad) == ""


def test_empty_and_very_short_inputs(cleaner):
    assert cleaner.clean("") == ""
    assert cleaner.clean("   ") == ""
    assert cleaner.clean("a") == "a"


def test_very_long_input_does_not_crash(cleaner):
    assert len(cleaner.clean("word " * 100_000)) > 0


def test_config_round_trip(cleaner):
    clone = TextCleaner.from_dict(cleaner.to_dict())
    sample = "Check &amp; http://x.io  THIS"
    assert clone.clean(sample) == cleaner.clean(sample)


def test_same_input_same_output_is_deterministic(cleaner):
    s = "I can&#39;t do this https://a.b"
    assert cleaner.clean(s) == cleaner.clean(s)


# ---------- clean_dataset ----------
def _cfg(**kw):
    base = dict(name="toy", file="x.csv", text_column="t", label_column="l",
                expected_labels=["a", "b"], label_map={"a": 0, "b": 1},
                split=SplitConfig(0.6, 0.2, 0.2))
    base.update(kw)
    return DatasetConfig(**base)


def test_clean_dataset_removes_each_problem_and_counts_it():
    df = pd.DataFrame({
        "t": ["good text one", None, "   ", "ok", "dup text", "dup text",
              "conflict", "conflict", "fine text two"],
        "l": ["a", "a", "a", "a", "a", "a", "a", "b", "b"],
    })
    out, log = clean_dataset(df, _cfg(), CleaningConfig(min_chars=3))
    assert log["removed"]["null_text_or_label"] == 1
    assert log["removed"]["too_short_after_cleaning"] == 2   # "   " and "ok"
    assert log["removed"]["conflicting_duplicates"] == 2     # both 'conflict' rows
    assert log["removed"]["exact_duplicates"] == 1
    assert set(out["text"]) == {"good text one", "dup text", "fine text two"}
    assert out["label"].tolist() == [0, 0, 1]
    assert log["rows_in"] - sum(log["removed"].values()) == log["rows_out"] == len(out)


def test_dedup_happens_after_cleaning():
    df = pd.DataFrame({"t": ["same &amp; text", "same & text"], "l": ["a", "a"]})
    out, _ = clean_dataset(df, _cfg(), CleaningConfig())
    assert len(out) == 1


def test_binary_view_created_when_configured():
    df = pd.DataFrame({"t": ["one one", "two two"], "l": ["a", "b"]})
    out, _ = clean_dataset(df, _cfg(binary_positive_label="b"), CleaningConfig())
    assert out.set_index("text")["is_suicidal"].to_dict() == {"one one": 0, "two two": 1}


# ---------- splitter ----------
def _toy_frame(n_per_class=100):
    return pd.DataFrame({
        "text": [f"t{i}" for i in range(2 * n_per_class)],
        "label": [0] * n_per_class + [1] * n_per_class})


def test_split_sizes_stratification_and_no_overlap():
    df = _toy_frame()
    parts = stratified_split(df, SplitConfig(0.7, 0.15, 0.15), seed=1)
    assert sum(len(p) for p in parts.values()) == len(df)
    texts = [set(p["text"]) for p in parts.values()]
    assert texts[0].isdisjoint(texts[1]) and texts[0].isdisjoint(texts[2]) and texts[1].isdisjoint(texts[2])
    for p in parts.values():
        assert abs(p["label"].mean() - 0.5) < 0.05


def test_split_is_reproducible_for_same_seed():
    df = _toy_frame()
    a = stratified_split(df, SplitConfig(0.7, 0.15, 0.15), seed=7)["test"]["text"].tolist()
    b = stratified_split(df, SplitConfig(0.7, 0.15, 0.15), seed=7)["test"]["text"].tolist()
    assert a == b


def test_split_rejects_tiny_classes():
    df = pd.DataFrame({"text": list("abcdefg"), "label": [0] * 6 + [1]})
    with pytest.raises(ValueError):
        stratified_split(df, SplitConfig(0.7, 0.15, 0.15), seed=1)


def test_split_fractions_must_sum_to_one():
    from src.config.settings import ConfigError
    with pytest.raises(ConfigError):
        SplitConfig(0.5, 0.2, 0.2)
