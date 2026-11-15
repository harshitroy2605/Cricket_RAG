"""Is a retrieved chunk relevant to a golden question?

Relevant = it comes from an acceptable document AND contains the question's evidence
phrase. Text is normalised first (case, quotes, Markdown symbols, whitespace) because
strategies present the same words differently (e.g. Markdown adds "**" and "- ").
A chunk boundary can cut the phrase, so partial matches count when the longest
shared run of characters covers at least `threshold` of the phrase.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_MARKDOWN = re.compile(r"[*#`>|]|^\s*-\s+", re.M)


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-")
    text = _MARKDOWN.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def evidence_coverage(evidence: str, text: str) -> float:
    """Fraction of the evidence phrase found as one contiguous run in `text` (0..1)."""
    ev, tx = normalize(evidence), normalize(text)
    if not ev:
        return 0.0
    if ev in tx:
        return 1.0
    # autojunk=False: otherwise difflib ignores frequent characters in long texts
    m = SequenceMatcher(None, ev, tx, autojunk=False).find_longest_match(0, len(ev), 0, len(tx))
    return m.size / len(ev)


def is_relevant(
    doc_id: str, text: str, accepted_doc_ids: list[str], evidence: str, threshold: float = 0.8
) -> bool:
    return doc_id in accepted_doc_ids and evidence_coverage(evidence, text) >= threshold
