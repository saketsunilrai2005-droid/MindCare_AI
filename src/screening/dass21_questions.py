"""DASS-21 instrument content (Module C) - data only, no logic.

Source and terms (verified, see PROJECT notes):
* Depression Anxiety Stress Scales, Lovibond & Lovibond (1995), Psychology
  Foundation of Australia / UNSW. The UNSW DASS page states the forms "may be
  downloaded and copied without restriction. However, the scales may not be
  modified or sold for profit." The FAQ states the questionnaire is public domain.
* Therefore the item wording, response labels and time frame below are kept
  VERBATIM and must not be reworded. Changing the time frame also makes results
  non-comparable with the normative data (UNSW FAQ 17).
* Item numbering and subscale membership were cross-checked against two
  independent public copies (PsyToolkit, Testable). The wording of items 4 and
  19 follows a health-service copy of the official form; punctuation of the
  examples ("eg," vs "e.g.,") differs slightly between copies. Compare with the
  official Dass21.pdf on the UNSW site before the final report.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

DEPRESSION = "depression"
ANXIETY = "anxiety"
STRESS = "stress"
SUBSCALES: Tuple[str, ...] = (DEPRESSION, ANXIETY, STRESS)

INSTRUCTIONS = (
    "Please read each statement and select a number 0, 1, 2 or 3 which indicates "
    "how much the statement applied to you over the past week. There are no right "
    "or wrong answers. Do not spend too much time on any statement."
)

# (value, label) - verbatim from the DASS-21 form
RESPONSE_OPTIONS: Tuple[Tuple[int, str], ...] = (
    (0, "Did not apply to me at all"),
    (1, "Applied to me to some degree, or some of the time"),
    (2, "Applied to me to a considerable degree, or a good part of time"),
    (3, "Applied to me very much, or most of the time"),
)
MIN_RESPONSE = 0
MAX_RESPONSE = 3

CITATION = ("Lovibond, S.H. & Lovibond, P.F. (1995). Manual for the Depression Anxiety "
            "Stress Scales (2nd ed.). Sydney: Psychology Foundation.")


@dataclass(frozen=True)
class Item:
    number: int
    text: str
    subscale: str


ITEMS: Tuple[Item, ...] = (
    Item(1, "I found it hard to wind down", STRESS),
    Item(2, "I was aware of dryness of my mouth", ANXIETY),
    Item(3, "I couldn't seem to experience any positive feeling at all", DEPRESSION),
    Item(4, "I experienced breathing difficulty (eg, excessively rapid breathing, "
            "breathlessness in the absence of physical exertion)", ANXIETY),
    Item(5, "I found it difficult to work up the initiative to do things", DEPRESSION),
    Item(6, "I tended to over-react to situations", STRESS),
    Item(7, "I experienced trembling (eg, in the hands)", ANXIETY),
    Item(8, "I felt that I was using a lot of nervous energy", STRESS),
    Item(9, "I was worried about situations in which I might panic and make a fool of myself", ANXIETY),
    Item(10, "I felt that I had nothing to look forward to", DEPRESSION),
    Item(11, "I found myself getting agitated", STRESS),
    Item(12, "I found it difficult to relax", STRESS),
    Item(13, "I felt down-hearted and blue", DEPRESSION),
    Item(14, "I was intolerant of anything that kept me from getting on with what I was doing", STRESS),
    Item(15, "I felt I was close to panic", ANXIETY),
    Item(16, "I was unable to become enthusiastic about anything", DEPRESSION),
    Item(17, "I felt I wasn't worth much as a person", DEPRESSION),
    Item(18, "I felt that I was rather touchy", STRESS),
    Item(19, "I was aware of the action of my heart in the absence of physical exertion "
             "(eg, sense of heart rate increase, heart missing a beat)", ANXIETY),
    Item(20, "I felt scared without any good reason", ANXIETY),
    Item(21, "I felt that life was meaningless", DEPRESSION),
)

ITEM_NUMBERS: Tuple[int, ...] = tuple(i.number for i in ITEMS)


def items_for(subscale: str) -> List[Item]:
    """Items belonging to one subscale, in questionnaire order."""
    if subscale not in SUBSCALES:
        raise ValueError(f"Unknown subscale '{subscale}'. Expected one of {SUBSCALES}")
    return [i for i in ITEMS if i.subscale == subscale]


def subscale_item_numbers() -> Dict[str, Tuple[int, ...]]:
    return {s: tuple(i.number for i in items_for(s)) for s in SUBSCALES}
