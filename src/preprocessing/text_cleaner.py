"""Meaning-preserving text cleaning (Module B).

Design rule: remove *noise* (HTML entities, URLs, zero-width characters,
irregular whitespace) but keep *signal*: case, negation, stop-words and
expressive punctuation. "I do not feel anxious" stays exactly that.

The same ``TextCleaner`` instance (built from the same ``CleaningConfig``) must
be used for training, validation, testing and live inference, so that the model
never sees differently-processed text at deployment.
"""
from __future__ import annotations

import html
import re
from dataclasses import asdict
from typing import Any, Dict, Iterable, List

from src.config.settings import CleaningConfig

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿]")
_WHITESPACE_RE = re.compile(r"\s+")


class TextCleaner:
    """Applies the configured cleaning steps to single strings or iterables."""

    def __init__(self, config: CleaningConfig) -> None:
        self.config = config

    def clean(self, text: Any) -> str:
        """Clean one text. Non-string / null input returns an empty string."""
        if text is None or not isinstance(text, str):
            return ""
        cfg = self.config
        out = text
        if cfg.unescape_html:
            # Reddit exports are often double-escaped (e.g. "&amp;#x200B;"), so unescape twice.
            out = html.unescape(html.unescape(out))
        if cfg.remove_zero_width:
            out = _ZERO_WIDTH_RE.sub("", out)
        out = _URL_RE.sub(f" {cfg.url_replacement} " if cfg.url_replacement else " ", out)
        if cfg.lowercase:
            out = out.lower()
        if cfg.collapse_whitespace:
            out = _WHITESPACE_RE.sub(" ", out)
        return out.strip()

    def clean_many(self, texts: Iterable[Any]) -> List[str]:
        return [self.clean(t) for t in texts]

    def to_dict(self) -> Dict[str, Any]:
        """Serializable config, saved next to the data so inference can reload it."""
        return asdict(self.config)

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "TextCleaner":
        return cls(CleaningConfig(**params))
