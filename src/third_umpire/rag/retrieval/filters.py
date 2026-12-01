"""Metadata filters applied inside Qdrant before ranking.

Two Test rule books apply to the same format: the standard (five-day) Test playing
conditions and the four-day Test playing conditions. Most clauses are identical, but some
differ (minimum overs per day, follow-on margin, hours of play). Both are tagged with the
format `test`, so a format filter alone cannot tell them apart, and a five-day question
was answered from the four-day rule (decision P5-1).

The manifest tags the four-day document with `variant: four_day`; the standard Test
document has no variant. So:
- a question that names a four-day Test keeps only chunks whose variant is four_day;
- a question that names a five-day Test excludes chunks whose variant is four_day;
- a plain "Test" question, or one naming both, searches both documents as before.
"""

from __future__ import annotations

import re
from typing import Literal

from qdrant_client import models

TestVariant = Literal["five_day", "four_day"]

_FIVE_DAY = re.compile(r"\b(five|5)[\s-]*day\b", re.I)
_FOUR_DAY = re.compile(r"\b(four|4)[\s-]*day\b", re.I)


_FORMATS = {
    "t20i": re.compile(r"\bT20\s*Is?\b|\bT20\s+international|\btwenty20\s+international", re.I),
    "odi": re.compile(r"\bODIs?\b|\bone[\s-]*day\s+international|\b50[\s-]*over", re.I),
    "test": re.compile(r"\bTests?\b|\btest\s+match|\b(five|four|4|5)[\s-]*day\b"),
}


def detect_format(question: str) -> str | None:
    """The single match format a question names, or None if it names none or several.

    "Test" is matched case-sensitively (as a format it is always capitalised), so the
    verb "test" does not count. With no single format, retrieval searches all formats
    and the answer must say where formats differ.
    """
    found = [fmt for fmt, pattern in _FORMATS.items() if pattern.search(question)]
    if not found and re.search(r"\btest\s+match", question, re.I):
        found = ["test"]
    return found[0] if len(found) == 1 else None


def detect_test_variant(question: str) -> TestVariant | None:
    """Which Test variant a question names, if exactly one."""
    five, four = bool(_FIVE_DAY.search(question)), bool(_FOUR_DAY.search(question))
    if five == four:  # neither, or a comparison of both
        return None
    return "five_day" if five else "four_day"


def build_filter(fmt: str | None, variant: TestVariant | None = None) -> models.Filter | None:
    """Format filter, narrowed to one Test rule book when the question names a variant."""
    must, must_not = [], []
    if fmt:
        must.append(
            models.FieldCondition(key="metadata.formats", match=models.MatchValue(value=fmt))
        )
    if fmt == "test" and variant == "four_day":
        must.append(
            models.FieldCondition(key="metadata.variant", match=models.MatchValue(value="four_day"))
        )
    elif fmt == "test" and variant == "five_day":
        must_not.append(
            models.FieldCondition(key="metadata.variant", match=models.MatchValue(value="four_day"))
        )
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)
