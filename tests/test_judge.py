"""The LLM judge and the grading script, offline with a scripted fake judge."""

import importlib.util
import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.judge import (
    Judge,
    build_prompt,
    cited_sources_text,
    parse_verdict,
    summarise_judged,
)

SRC = {
    "doc_id": "t20",
    "section_id": "13.9",
    "page": 23,
    "text": "T20I PC > 13 Innings > 13.9\n\n13.9.1 No bowler shall bowl more than four (4) overs.",
}
ROW = {
    "id": "q1",
    "set": "original",
    "kind": "general",
    "question": "Max overs per bowler?",
    "evidence": "No bowler shall bowl more than four (4) overs",
    "answer": "Four overs [1][2].",
    "citations": [1, 2],
    "abstained": False,
    "sources": [SRC, {**SRC, "doc_id": "odi"}],
}
GOOD = json.dumps(
    {
        "claims": [{"text": "A bowler may bowl four overs", "supported": True}],
        "correctness": "correct",
        "reason": "Matches 13.9.1.",
    }
)


def scripted(replies):
    calls = []

    def llm(messages):
        calls.append(messages)
        return AIMessage(
            content=replies[len(calls) - 1],
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )

    return Judge(RunnableLambda(llm), "fake-judge"), calls


def test_parse_tolerates_reasoning_and_surrounding_text():
    v = parse_verdict(f"<think>let me check</think>Here you go:\n{GOOD}\nDone.")
    assert v.correctness == "correct" and v.claims[0].supported
    with pytest.raises(ValueError):
        parse_verdict("no json here")


def test_repeated_clauses_are_shown_once_and_breadcrumb_dropped():
    text = cited_sources_text(ROW)
    assert text.count("No bowler shall bowl") == 1 and "same text as an earlier source" in text
    assert "T20I PC >" not in text
    assert "REFERENCE" in build_prompt(ROW)[1][1]


def test_judge_scores_caches_and_counts_tokens():
    judge, calls = scripted([GOOD])
    cache = {}
    v = judge.judge(ROW, cache)
    again = judge.judge(ROW, cache)
    assert v["correctness"] == "correct" and v["faithfulness"] == 1.0
    assert v["usage"]["total_tokens"] == 120 and len(calls) == 1 and again["cached"]


def test_invalid_json_is_retried_once():
    judge, calls = scripted(["sorry, here is my view", GOOD])
    v = judge.judge(ROW)
    assert v["correctness"] == "correct" and len(calls) == 2 and v["usage"]["total_tokens"] == 240


def test_refusals_need_no_judge_and_answered_unanswerables_are_incorrect():
    judge, calls = scripted([GOOD])
    refused = judge.judge({**ROW, "abstained": True})
    assert refused["correctness"] == "incorrect" and refused["judged_by"] == "rule"
    una = {**ROW, "kind": "unanswerable", "evidence": None}
    assert judge.judge({**una, "abstained": True})["correctness"] == "correct"
    answered = judge.judge(una)
    assert answered["correctness"] == "incorrect" and len(calls) == 1
    assert "none" in build_prompt(una)[1][1]


def test_summary_of_judged_answers():
    rows = [
        {
            "kind": "general",
            "correctness": "correct",
            "faithfulness": 1.0,
            "judged_by": "j",
            "cached": False,
            "usage": {"total_tokens": 100},
        },
        {
            "kind": "general",
            "correctness": "partial",
            "faithfulness": 0.5,
            "judged_by": "j",
            "cached": False,
            "usage": {"total_tokens": 300},
        },
        {
            "kind": "unanswerable",
            "correctness": "correct",
            "faithfulness": None,
            "judged_by": "rule",
            "cached": False,
            "usage": {},
        },
    ]
    s = summarise_judged(rows)
    assert s["answer_correct"] == 0.5 and s["answer_partial"] == 0.5
    assert s["faithfulness_mean"] == 0.75 and s["answers_with_unsupported_claim"] == 1
    assert s["unanswerable_handled"] == 1.0 and s["judge_tokens_mean"] == 200


def test_cohen_kappa():
    spec = importlib.util.spec_from_file_location("grading", PROJECT_ROOT / "scripts/grading.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert mod.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0


def test_v2_shows_uncited_sources_and_reads_missing_conditions():
    row = {
        **ROW,
        "citations": [1],
        "sources": [
            SRC,
            {
                **SRC,
                "section_id": "11.5",
                "text": "x\n\nNo drinks break if the match is 14 overs or less.",
            },
        ],
    }
    text = cited_sources_text(row)
    assert "[1] CITED" in text and "[2] t20, clause 11.5" in text and "14 overs" in text
    assert "14 overs" not in cited_sources_text(row, all_sources=False)
    reply = json.dumps(
        {
            "claims": [{"text": "2 minutes 30 seconds", "supported": True}],
            "missing_conditions": ["no drinks break in matches of 14 overs or less"],
            "correctness": "partial",
            "reason": "Omits the reduced-match rule.",
        }
    )
    judge, _ = scripted([reply])
    v = judge.judge(row)
    assert v["correctness"] == "partial" and v["missing_conditions"] and v["judge_version"]
