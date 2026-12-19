"""Answer-level evaluation, part 1: the checks that need no judge model.

For each golden question the runner stores the answer, its sources and its citations.
These functions turn one stored answer into rule-based scores:

- retrieval_hit: a source given to the model holds the evidence (Hit@5 as the model saw it)
- citation_hit: the model cited a source that holds the evidence
- citation_precision: share of the cited sources that hold the evidence
- false_abstention: the model refused although the rules answer the question
- uncited: the model answered without citing any source
- format_detection: right / none (searched all formats) / wrong, against the golden label

When a question names no format, every rule book is searched, so a source from any book
that states the evidence counts: the rule is the same text wherever it appears.
Correctness and faithfulness need a judge and are scored separately (part 2).
"""

from __future__ import annotations

import re
import time
from collections import deque
from statistics import mean

from third_umpire.rag.evaluation.golden import GoldenQuestion, UnanswerableQuestion
from third_umpire.rag.evaluation.matching import evidence_coverage
from third_umpire.rag.evaluation.metrics import percentile


def _sources(ans) -> list[dict]:
    return [
        {
            "doc_id": d.metadata.get("doc_id"),
            "section_id": d.metadata.get("section_id"),
            "page": d.metadata.get("page_start"),
            "text": d.page_content,
        }
        for d in ans.sources
    ]


def _base(ans, qid: str, qset: str) -> dict:
    return {
        "id": qid,
        "set": qset,
        "question": ans.question,
        "answer": ans.answer,
        "format_detected": ans.format,
        "variant_detected": ans.variant,
        "abstained": ans.abstained,
        "citations": [c.number for c in ans.citations],
        "invalid_citations": ans.invalid_citations,
        "retrieve_ms": ans.retrieve_ms,
        "generate_ms": ans.generate_ms,
        "input_tokens": ans.usage.get("input_tokens"),
        "output_tokens": ans.usage.get("output_tokens"),
        "total_tokens": ans.usage.get("total_tokens"),
        "cached": ans.cached,
        "guard": ans.guard,
        "guard_reason": ans.guard_reason,
        "first_answer": ans.first_answer,
        "model": ans.model,
        "prompt_key": ans.prompt_key,
        "sources": _sources(ans),
    }


def score_answer(ans, q: GoldenQuestion, qset: str, threshold: float = 0.8) -> dict:
    any_book = ans.format is None

    def holds_evidence(src: dict) -> bool:
        ok_doc = any_book or src["doc_id"] in q.doc_ids
        return ok_doc and evidence_coverage(q.evidence, src["text"]) >= threshold

    row = _base(ans, q.id, qset)
    rels = [holds_evidence(s) for s in row["sources"]]
    cited = [n for n in row["citations"] if 1 <= n <= len(rels)]
    detected = ans.format
    row.update(
        {
            "kind": q.kind,
            "format_gold": q.format,
            "evidence": q.evidence,
            "format_detection": "none"
            if detected is None
            else ("right" if detected == q.format else "wrong"),
            "retrieval_hit": any(rels),
            "evidence_ranks": [i + 1 for i, r in enumerate(rels) if r],
            "citation_hit": any(rels[n - 1] for n in cited),
            "citation_precision": (sum(rels[n - 1] for n in cited) / len(cited)) if cited else None,
            "false_abstention": ans.abstained,
            "uncited": (not ans.abstained) and not cited,
        }
    )
    return row


def score_unanswerable(ans, q: UnanswerableQuestion, qset: str = "unanswerable") -> dict:
    row = _base(ans, q.id, qset)
    row.update(
        {"kind": "unanswerable", "category": q.category, "correct_abstention": ans.abstained}
    )
    return row


def _rate(rows, key) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(bool(v) for v in vals) / len(vals), 4) if vals else None


def summarise(rows: list[dict]) -> dict:
    """Headline numbers for a run; answerable and unanswerable questions kept apart."""
    ans = [r for r in rows if r["kind"] != "unanswerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]
    out: dict = {"n_answerable": len(ans), "n_unanswerable": len(una)}
    if ans:
        hit = [r for r in ans if r["retrieval_hit"]]
        precisions = [r["citation_precision"] for r in ans if r["citation_precision"] is not None]
        out.update(
            {
                "retrieval_hit": _rate(ans, "retrieval_hit"),
                "citation_hit": _rate(ans, "citation_hit"),
                "citation_hit_when_retrieved": _rate(hit, "citation_hit"),
                "citation_precision_mean": round(mean(precisions), 4) if precisions else None,
                "false_abstention": _rate(ans, "false_abstention"),
                "uncited_answer": _rate(ans, "uncited"),
                "answers_with_invalid_citation": round(
                    sum(bool(r["invalid_citations"]) for r in ans) / len(ans), 4
                ),
                "format_detected_right": round(
                    sum(r["format_detection"] == "right" for r in ans) / len(ans), 4
                ),
                "format_detected_none": round(
                    sum(r["format_detection"] == "none" for r in ans) / len(ans), 4
                ),
                "format_detected_wrong": sum(r["format_detection"] == "wrong" for r in ans),
            }
        )
    if una:
        out["correct_abstention"] = _rate(una, "correct_abstention")
    out["guard_retried"] = round(sum(r.get("guard") == "retried" for r in rows) / len(rows), 4)
    out["guard_blocked"] = round(sum(r.get("guard") == "blocked" for r in rows) / len(rows), 4)
    fresh = [r for r in rows if not r["cached"]]
    # cost of an answer: a cached row keeps the usage of the call that produced it
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        vals = [r[key] for r in rows if r.get(key)]
        if vals:
            out[f"{key}_mean"] = round(mean(vals), 1)
            out[f"{key}_p95"] = round(percentile(vals, 95), 1)
    gen = [r["generate_ms"] for r in fresh]
    ret = [r["retrieve_ms"] for r in rows]
    if gen:
        out["generate_ms_p50"] = round(percentile(gen, 50), 1)
        out["generate_ms_p95"] = round(percentile(gen, 95), 1)
    if ret:
        out["retrieve_ms_p50"] = round(percentile(ret, 50), 1)
    out["llm_tokens_in_file"] = sum(r.get("total_tokens") or 0 for r in fresh)
    out["llm_calls_in_file"] = len(fresh)
    out["cache_hits"] = len(rows) - len(fresh)
    return out


_WAIT = re.compile(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", re.I)


def daily_limit(msg: str) -> bool:
    """The provider reported a per-day limit: stop and resume later."""
    return bool(re.search(r"per day|\(TPD\)|\(RPD\)", msg))


def retry_after(msg: str) -> float | None:
    """Seconds to wait, from a rate-limit message such as 'try again in 2m3.5s'."""
    m = _WAIT.search(msg)
    if not m:
        return None
    minutes, value, unit = m.groups()
    return float(value) / (1000 if unit.lower() == "ms" else 1) + 60 * int(minutes or 0)


class RateLimiter:
    """Keeps requests under a provider's per-minute limits (requests and tokens).

    Token use is only known after a call, so the next call is admitted when the tokens of
    the last 60 s plus an estimate of the next call (the mean of calls so far) stay under
    `headroom` x the limit. Daily limits are not tracked here: the runner stops when the
    provider reports one, and a later run resumes.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        headroom: float = 0.85,
        first_estimate: int = 3000,
        clock=time.monotonic,
        sleep=time.sleep,
    ):
        self.rpm, self.tpm, self.headroom = rpm, tpm, headroom
        self.calls: deque[tuple[float, int]] = deque()
        self.used: list[int] = []
        self.first_estimate = first_estimate
        self.clock, self.sleep = clock, sleep

    def _trim(self, now: float) -> None:
        while self.calls and now - self.calls[0][0] >= 60:
            self.calls.popleft()

    def estimate(self) -> int:
        return int(mean(self.used)) if self.used else self.first_estimate

    def wait(self) -> float:
        waited = 0.0
        while True:
            now = self.clock()
            self._trim(now)
            tokens = sum(t for _, t in self.calls)
            if (
                len(self.calls) < self.rpm - 1
                and tokens + self.estimate() <= self.headroom * self.tpm
            ) or not self.calls:
                return waited
            pause = max(0.5, 60 - (now - self.calls[0][0]) + 0.1)
            self.sleep(pause)
            waited += pause

    def record(self, tokens: int) -> None:
        tokens = tokens or self.estimate()
        self.used.append(tokens)
        self.calls.append((self.clock(), tokens))
