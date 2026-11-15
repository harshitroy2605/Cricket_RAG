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
