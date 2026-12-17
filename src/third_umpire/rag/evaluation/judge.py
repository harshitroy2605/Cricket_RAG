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

JUDGE_PROMPT_VERSION = "judge_v1"

SYSTEM = (
    "You grade answers from a cricket rules assistant. Be strict and literal. Reply with JSON only."
)

TEMPLATE = """QUESTION:
{question}

REFERENCE (the exact rule-book text that answers the question):
{reference}

ANSWER TO GRADE:
{answer}

SOURCES CITED BY THE ANSWER:
{sources}

Tasks:
1. List every factual claim in the ANSWER (ignore citation markers like [2]). For each
   claim set "supported": true only if the SOURCES state it. Paraphrase is fine; every
   number must match the sources exactly.
2. Set "correctness":
   - "correct": states the rule in the REFERENCE accurately and answers the question.
   - "partial": right in substance but misses a condition the question needs,
     or adds a wrong detail.
   - "incorrect": contradicts the REFERENCE, gives a different rule,
     or does not answer the question.
   If the REFERENCE says "none", the question is outside the rule books: any answer is "incorrect".

Return only this JSON:
{{"claims": [{{"text": "...", "supported": true}}],
 "correctness": "correct", "reason": "one sentence"}}"""


class Claim(BaseModel):
    text: str
    supported: bool


class Verdict(BaseModel):
    claims: list[Claim]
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


def cited_sources_text(row: dict) -> str:
    """The sources the answer cites, numbered as in the answer; repeated clauses shown once."""
    seen, parts = set(), []
    for n in row["citations"]:
        if not 1 <= n <= len(row["sources"]):
            continue
        src = row["sources"][n - 1]
        body = src["text"].split("\n", 1)[-1].strip()  # drop the breadcrumb line
        if body in seen:
            parts.append(f"[{n}] (same text as an earlier source)")
            continue
        seen.add(body)
        parts.append(f"[{n}] {src['doc_id']}, clause {src['section_id']}\n{body}")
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
        "reason": "refused",
        "judged_by": "rule",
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
            "reason": verdict.reason,
            "judged_by": self.model_name,
            "usage": usage,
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
