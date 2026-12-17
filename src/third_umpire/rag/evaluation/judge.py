"""Answer-level evaluation, part 2: an LLM judge for correctness and faithfulness.

The judge reads one stored answer and returns, as JSON:
- claims: every factual claim in the answer, each marked supported or not by the
  sources the answer cites (faithfulness = supported claims / all claims);
- correctness: correct | partial | incorrect against the golden reference text.

Design choices (decision P6-6):
- The judge is a different model family from the answer model, so it does not
  favour answers written in its own style.
- Faithfulness is checked only against the sources the answer cites: a claim must be
  backed by what it points to. Identical clauses from several rule books are shown once.
- Answers that refused are scored by rule, without a judge call: a refusal on an
  answerable question is incorrect; on an unanswerable one it is correct.
- Verdicts are cached by a hash of judge model + prompt, so unchanged answers are
  never judged twice. The judge is trusted only after comparison with hand grading.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, ValidationError

from third_umpire.config import get_settings

JUDGE_PROMPT_VERSION = "judge_v2"

# The grading standard (decision P6-7), shared with the answer prompt grounded_v2:
# an answer is complete only if it includes every condition or exception in the rules
# that could change the answer in the situation the question describes or leaves open
# (e.g. a reduced match when the question does not say the match is full length).
# Related rules that do not change the answer are optional.
STANDARD = """\
   - "correct": accurate, answers the question, and includes every condition or exception
     in the SOURCES that could change the answer in the situation the question describes
     or leaves unspecified (for example a reduced, interrupted or shortened match when the
     question does not say the match is full length).
   - "partial": accurate, but leaves out such a condition or exception, or adds a wrong
     minor detail. Name what is missing in "missing_conditions".
   - "incorrect": contradicts the REFERENCE, gives a different rule, or does not answer
     the question.
   Related rules that would not change the answer are optional: leaving them out does
   not make an answer partial."""

SYSTEM = (
    "You grade answers from a cricket rules assistant. Be strict and literal. Reply with JSON only."
)

TEMPLATE = (
    """QUESTION:
{question}

REFERENCE (the exact rule-book text that answers the question):
{reference}

ANSWER TO GRADE:
{answer}

SOURCES (the passages the assistant was given; those the answer cites are marked CITED):
{sources}

Tasks:
1. List every factual claim in the ANSWER (ignore citation markers like [2]). For each
   claim set "supported": true only if a CITED source states it. Paraphrase is fine; every
   number must match exactly. Whether the claim answers the question does not matter here.
2. Set "correctness":
"""
    + STANDARD
    + """
   If the REFERENCE says "none", the question is outside the rule books: any answer is
   "incorrect".

Return only this JSON:
{{"claims": [{{"text": "...", "supported": true}}], "missing_conditions": [],
 "correctness": "correct", "reason": "one sentence"}}"""
)


class Claim(BaseModel):
    text: str
    supported: bool


class Verdict(BaseModel):
    claims: list[Claim]
    missing_conditions: list[str] = []
    correctness: Literal["correct", "partial", "incorrect"]
    reason: str = ""


_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_verdict(text: str) -> Verdict:
    """Read the judge's JSON, tolerating reasoning blocks and text around the object."""
    text = _THINK.sub("", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in judge reply")
    return Verdict.model_validate(json.loads(text[start : end + 1]))


def cited_sources_text(row: dict, all_sources: bool = True) -> str:
    """The sources as the judge sees them, numbered as in the answer.

    All retrieved sources are shown so the judge can tell whether a condition that changes
    the answer was available and left out; those the answer cites are marked CITED.
    A clause repeated across rule books is shown once.
    """
    cited, seen, parts = set(row["citations"]), set(), []
    numbers = range(1, len(row["sources"]) + 1) if all_sources else sorted(cited)
    for n in numbers:
        if not 1 <= n <= len(row["sources"]):
            continue
        src = row["sources"][n - 1]
        mark = " CITED" if n in cited else ""
        body = src["text"].split("\n", 1)[-1].strip()  # drop the breadcrumb line
        if body in seen:
            parts.append(f"[{n}]{mark} (same text as an earlier source)")
            continue
        seen.add(body)
        parts.append(f"[{n}]{mark} {src['doc_id']}, clause {src['section_id']}\n{body}")
    return "\n\n".join(parts) or "(none)"


def build_prompt(row: dict) -> list[tuple[str, str]]:
    reference = row.get("evidence") or "none"
    return [
        ("system", SYSTEM),
        (
            "human",
            TEMPLATE.format(
                question=row["question"],
                reference=reference,
                answer=row["answer"],
                sources=cited_sources_text(row),
            ),
        ),
    ]


def rule_verdict(row: dict) -> dict | None:
    """Verdicts that need no judge: refusals."""
    if not row["abstained"]:
        return None
    unanswerable = row["kind"] == "unanswerable"
    return {
        "correctness": "correct" if unanswerable else "incorrect",
        "claims": [],
        "faithfulness": None,
        "missing_conditions": [],
        "reason": "refused",
        "judged_by": "rule",
        "judge_version": JUDGE_PROMPT_VERSION,
    }


def get_judge_llm(model: str | None = None):
    from langchain_groq import ChatGroq

    s = get_settings()
    if s.groq_api_key is None:
        raise RuntimeError("TU_GROQ_API_KEY is not set")
    kwargs = {"reasoning_effort": s.judge_reasoning_effort} if s.judge_reasoning_effort else {}
    return ChatGroq(
        model=model or s.judge_model,
        api_key=s.groq_api_key,
        temperature=0,
        timeout=s.llm_timeout_s,
        max_retries=2,
        **kwargs,
    )


class Judge:
    def __init__(self, llm, model_name: str):
        self.llm, self.model_name = llm, model_name

    def key(self, prompt: list[tuple[str, str]]) -> str:
        raw = f"{self.model_name}\n{JUDGE_PROMPT_VERSION}\n" + "\n".join(c for _, c in prompt)
        return hashlib.sha1(raw.encode()).hexdigest()

    def judge(self, row: dict, cache: dict | None = None) -> dict:
        """One verdict for one stored answer, with token usage and cache status."""
        if (fixed := rule_verdict(row)) is not None:
            return {**fixed, "usage": {}, "cached": False, "judge_key": ""}
        prompt = build_prompt(row)
        key = self.key(prompt)
        if cache is not None and key in cache:
            return {**cache[key], "cached": True, "judge_key": key}
        usage: dict = {}
        messages = list(prompt)
        for attempt in range(2):  # one retry if the reply is not valid JSON
            msg = self.llm.invoke(messages)
            for k, v in (getattr(msg, "usage_metadata", None) or {}).items():
                if isinstance(v, int):
                    usage[k] = usage.get(k, 0) + v
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            try:
                verdict = parse_verdict(text)
                break
            except (ValueError, ValidationError, json.JSONDecodeError) as e:
                if attempt == 1:
                    raise RuntimeError(f"judge reply not valid JSON for {row['id']}: {e}") from e
                messages = prompt + [("ai", text), ("human", "Return only the JSON object.")]
        claims = [c.model_dump() for c in verdict.claims]
        faithful = (sum(c["supported"] for c in claims) / len(claims)) if claims else None
        if row["kind"] == "unanswerable":  # answered a question the rules do not cover
            verdict.correctness = "incorrect"
        result = {
            "correctness": verdict.correctness,
            "claims": claims,
            "faithfulness": faithful,
            "missing_conditions": verdict.missing_conditions,
            "reason": verdict.reason,
            "judged_by": self.model_name,
            "usage": usage,
            "judge_version": JUDGE_PROMPT_VERSION,
        }
        if cache is not None:
            cache[key] = {k: v for k, v in result.items()}
        return {**result, "cached": False, "judge_key": key}


def summarise_judged(rows: list[dict]) -> dict:
    """Correctness shares and faithfulness, answerable and unanswerable kept apart."""
    out: dict = {}
    ans = [r for r in rows if r["kind"] != "unanswerable"]
    if ans:
        n = len(ans)
        for label in ("correct", "partial", "incorrect"):
            out[f"answer_{label}"] = round(sum(r["correctness"] == label for r in ans) / n, 4)
        faith = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
        if faith:
            out["faithfulness_mean"] = round(sum(faith) / len(faith), 4)
            out["fully_faithful_answers"] = round(sum(f == 1.0 for f in faith) / len(faith), 4)
            out["answers_with_unsupported_claim"] = sum(f < 1.0 for f in faith)
    una = [r for r in rows if r["kind"] == "unanswerable"]
    if una:
        out["unanswerable_handled"] = round(
            sum(r["correctness"] == "correct" for r in una) / len(una), 4
        )
    calls = [r for r in rows if r["judged_by"] not in ("rule",) and not r["cached"]]
    tokens = [r["usage"].get("total_tokens", 0) for r in calls if r.get("usage")]
    out["judge_calls"] = len(calls)
    if tokens:
        out["judge_tokens_mean"] = round(sum(tokens) / len(tokens), 1)
        out["judge_tokens_spent"] = sum(tokens)
    return out
