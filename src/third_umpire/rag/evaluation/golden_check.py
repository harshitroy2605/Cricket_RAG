"""Check and clean a question set written by someone else (e.g. another AI).

An answer key is only trustworthy if every evidence phrase really appears, word for
word, in every document it names. Externally written sets often fail that: phrases get
paraphrased, shortened or attributed to the wrong document. This module checks each
line and, where it is safe, repairs it:

- documents that do not contain the evidence are removed from `doc_ids` (a stricter
  answer key, never a looser one); if none remain, the question is rejected;
- documents of a different format than the question are removed the same way.

It also measures how much each question reuses its evidence wording, because a test set
that copies the document's words flatters keyword search.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from third_umpire.rag.evaluation.golden import GoldenQuestion
from third_umpire.rag.evaluation.matching import evidence_coverage, normalize

_WORD = re.compile(r"[a-z0-9]+")


def evidence_overlap(question: str, evidence: str) -> float:
    """Share of the evidence's content words (4+ letters) that also appear in the question."""
    ev = {w for w in _WORD.findall(normalize(evidence)) if len(w) >= 4}
    if not ev:
        return 0.0
    qw = set(_WORD.findall(normalize(question)))
    return len(ev & qw) / len(ev)


@dataclass
class CheckResult:
    kept: list[GoldenQuestion] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)  # "line N (id): reason"
    repaired: list[str] = field(default_factory=list)  # "id: removed doc X (reason)"
    warnings: list[str] = field(default_factory=list)


def parse_lines(raw: str) -> list[tuple[int, str]]:
    """Non-empty lines, ignoring Markdown code fences an AI may have added."""
    out = []
    for n, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("```"):
            out.append((n, line))
    return out


def check_set(
    raw: str, texts: dict[str, str], doc_formats: dict[str, list[str]], prefix: str = ""
) -> CheckResult:
    res = CheckResult()
    seen: set[str] = set()
    for n, line in parse_lines(raw):
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            res.rejected.append(f"line {n}: not valid JSON ({e.msg})")
            continue
        if prefix and isinstance(data, dict) and "id" in data:
            data["id"] = f"{prefix}-{data['id']}"
        try:
            q = GoldenQuestion.model_validate(data)
        except ValidationError as e:
            fields = ", ".join(".".join(map(str, err["loc"])) for err in e.errors())
            res.rejected.append(f"line {n}: wrong or missing fields ({fields})")
            continue
        if q.id in seen:
            res.rejected.append(f"line {n} ({q.id}): duplicate id")
            continue

        keep_docs = []
        best = 0.0
        for doc_id in q.doc_ids:
            if doc_id not in texts:
                res.repaired.append(f"{q.id}: removed unknown document {doc_id}")
                continue
            if q.format not in doc_formats[doc_id]:
                res.repaired.append(f"{q.id}: removed {doc_id} (not a {q.format} document)")
                continue
            cov = evidence_coverage(q.evidence, texts[doc_id])
            best = max(best, cov)
            if cov < 1.0:
                res.repaired.append(f"{q.id}: removed {doc_id} (evidence only {cov:.0%} found)")
                continue
            keep_docs.append(doc_id)
        if not keep_docs:
            res.rejected.append(
                f"line {n} ({q.id}): evidence not found verbatim in any listed document "
                f"(best match {best:.0%})"
            )
            continue

        q = q.model_copy(update={"doc_ids": keep_docs})
        words = len(q.evidence.split())
        if words < 5:
            res.warnings.append(f"{q.id}: evidence is only {words} words (may match many places)")
        if (ov := evidence_overlap(q.question, q.evidence)) >= 0.8:
            res.warnings.append(f"{q.id}: question reuses {ov:.0%} of the evidence's words")
        seen.add(q.id)
        res.kept.append(q)
    return res
