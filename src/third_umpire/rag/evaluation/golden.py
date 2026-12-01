"""Golden question set: questions with a known answer location (the answer key).

Each question names the format it is about, which documents may answer it, the
clause, and an EVIDENCE phrase copied verbatim from the document. Evidence makes
relevance judgement strategy-agnostic: a chunk is relevant if it contains the
phrase, whatever chunker produced it (no strategy has to share section ids).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class GoldenQuestion(BaseModel):
    id: str
    question: str
    format: Literal["test", "odi", "t20i"]
    doc_ids: list[str]  # any of these documents is an acceptable source
    section_id: str
    evidence: str  # verbatim phrase that answers the question
    kind: Literal["general", "format_specific"]


def load_golden(path: Path) -> list[GoldenQuestion]:
    with open(path, encoding="utf-8") as f:
        return [GoldenQuestion.model_validate(json.loads(line)) for line in f if line.strip()]


def load_golden_sets(paths: list[Path]) -> list[GoldenQuestion]:
    """Several question files evaluated together; ids must be unique across them."""
    questions = [q for p in paths for q in load_golden(p)]
    ids = [q.id for q in questions]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"duplicate question ids across files: {dupes[:10]}")
    return questions


class UnanswerableQuestion(BaseModel):
    """A question the ICC playing conditions do not answer; the right reply is to abstain."""

    id: str
    question: str
    category: str  # e.g. history, statistics, other_competition, other_sport, prediction


def load_unanswerable(path: Path) -> list[UnanswerableQuestion]:
    with open(path, encoding="utf-8") as f:
        return [UnanswerableQuestion.model_validate(json.loads(line)) for line in f if line.strip()]
