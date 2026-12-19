"""Answer evaluation, offline: rule-based scoring, pacing, prompt cache, runner helpers."""

import importlib.util
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.answers import (
    RateLimiter,
    score_answer,
    score_unanswerable,
    summarise,
)
from third_umpire.rag.evaluation.golden import (
    GoldenQuestion,
    UnanswerableQuestion,
    load_unanswerable,
)
from third_umpire.rag.generation import NOT_COVERED, RulesQA
from third_umpire.rag.generation.answer import Answer, parse_citations
from third_umpire.rag.indexing import ensure_index, get_client
from third_umpire.rag.retrieval import get_retriever

EVIDENCE = "Underarm bowling shall not be permitted"


def doc(doc_id, text, fmt="t20i"):
    return Document(
        page_content=text,
        metadata={
            "doc_id": doc_id,
            "doc_title": doc_id,
            "formats": [fmt],
            "section_id": "21.1",
            "page_start": 35,
        },
    )


SOURCES = [
    doc("odi", "Unrelated text about the toss."),
    doc("t20", f"21.1.2 {EVIDENCE}."),
    doc("odi", f"21.1.2 {EVIDENCE}.", "odi"),
]
GQ = GoldenQuestion(
    id="q1",
    question="Can you bowl underarm in a T20I?",
    format="t20i",
    doc_ids=["t20"],
    section_id="21.1",
    evidence=EVIDENCE,
    kind="general",
)


def answer(text, fmt="t20i", sources=SOURCES, usage=None, cached=False):
    abstained = text == NOT_COVERED
    cits, bad = ([], []) if abstained else parse_citations(text, sources)
    return Answer(
        "Can you bowl underarm?",
        text,
        fmt,
        None,
        cits,
        bad,
        abstained,
        sources,
        10.0,
        500.0,
        "m",
        usage=usage or {"input_tokens": 900, "output_tokens": 100, "total_tokens": 1000},
        cached=cached,
        prompt_key="k",
    )


def test_citation_scoring_respects_accepted_books():
    row = score_answer(answer("Not permitted [2]. Also [3]."), GQ, "original")
    # source 3 holds the evidence but comes from the ODI book, not accepted for a T20I question
    assert row["retrieval_hit"] and row["citation_hit"] and row["evidence_ranks"] == [2]
    assert row["citation_precision"] == 0.5 and row["format_detection"] == "right"
    wrong = score_answer(answer("Not permitted [1]."), GQ, "original")
    assert wrong["retrieval_hit"] and not wrong["citation_hit"]


def test_question_without_format_accepts_any_book_stating_the_rule():
    row = score_answer(answer("Not permitted [3].", fmt=None), GQ, "original")
    assert row["citation_hit"] and row["format_detection"] == "none"
    assert row["evidence_ranks"] == [2, 3]


def test_abstention_uncited_and_unanswerable():
    refused = score_answer(answer(NOT_COVERED), GQ, "original")
    assert refused["false_abstention"] and not refused["uncited"]
    bare = score_answer(answer("It is not permitted."), GQ, "original")
    assert bare["uncited"] and bare["citation_precision"] is None
    uq = UnanswerableQuestion(id="u1", question="Who won in 2011?", category="history")
    assert score_unanswerable(answer(NOT_COVERED), uq)["correct_abstention"]
    assert not score_unanswerable(answer("India [1]."), uq)["correct_abstention"]


def test_summary_keeps_answerable_and_unanswerable_apart_and_counts_spend():
    uq = UnanswerableQuestion(id="u1", question="x", category="history")
    rows = [
        score_answer(answer("Not permitted [2]."), GQ, "original"),
        score_answer(
            answer("Not permitted [1].", cached=True, usage={"total_tokens": 99999}), GQ, "original"
        ),
        score_unanswerable(answer(NOT_COVERED), uq),
    ]
    s = summarise(rows)
    assert s["n_answerable"] == 2 and s["n_unanswerable"] == 1
    assert s["citation_hit"] == 0.5 and s["correct_abstention"] == 1.0
    assert s["llm_tokens_in_file"] == 2000 and s["cache_hits"] == 1 and s["llm_calls_in_file"] == 2
    assert s["total_tokens_mean"] == round((1000 + 99999 + 1000) / 3, 1)


def test_rate_limiter_waits_for_the_token_window():
    t = [0.0]
    lim = RateLimiter(
        rpm=30, tpm=8000, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s)
    )
    assert lim.wait() == 0
    lim.record(3000)
    assert lim.wait() == 0  # 3000 + estimate 3000 <= 6800
    lim.record(3000)
    waited = lim.wait()  # 6000 + 3000 > 6800: must wait for the first call to leave the window
    assert waited >= 59 and t[0] >= 60


def test_prompt_cache_skips_the_model_and_keeps_usage():
    client, emb = get_client(":memory:"), DeterministicFakeEmbedding(size=16)
    ensure_index(client, "t", SOURCES[:2], emb, {})
    calls = []

    def llm(prompt_value):
        calls.append(1)
        return AIMessage(
            content="Not permitted [1].",
            usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
        )

    qa = RulesQA(
        get_retriever("dense", client=client, collection="t", embedder=emb),
        RunnableLambda(llm),
        model_name="m",
    )
    cache = {}
    first = qa.ask("Can you bowl underarm in a T20I?", cache=cache)
    second = qa.ask("Can you bowl underarm in a T20I?", cache=cache)
    assert len(calls) == 1 and not first.cached and second.cached
    assert first.usage["total_tokens"] == 55 == second.usage["total_tokens"]
    assert second.generate_ms == 0 and first.prompt_key == second.prompt_key


def test_unanswerable_set_is_valid():
    qs = load_unanswerable(PROJECT_ROOT / "eval/golden/rules_unanswerable_v1.jsonl")
    assert len(qs) == 30 and len({q.id for q in qs}) == 30


def test_runner_parses_provider_limit_messages():
    path = Path(PROJECT_ROOT / "scripts" / "run_answers.py")
    spec = importlib.util.spec_from_file_location("run_answers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tpm = (
        "Rate limit reached for model openai/gpt-oss-120b on tokens per minute (TPM): "
        "Limit 8000, Used 7000, Requested 2000. Please try again in 7.66s."
    )
    tpd = "Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 2m3.5s"
    assert mod.retry_after(tpm) == 7.66 and not mod.daily_limit(tpm)
    assert mod.daily_limit(tpd) and mod.retry_after(tpd) == 123.5
    assert mod.retry_after("try again in 450ms") == 0.45


def _qa_scripted(replies):
    """RulesQA over a one-chunk index whose fake model returns `replies` in order."""
    client, emb = get_client(":memory:"), DeterministicFakeEmbedding(size=16)
    ensure_index(
        client, "g", [doc("t20", "13.9.1 No bowler shall bowl more than four (4) overs.")], emb, {}
    )
    seen = []

    def llm(messages):
        seen.append(messages)
        return AIMessage(
            content=replies[len(seen) - 1],
            usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        )

    qa = RulesQA(
        get_retriever("dense", client=client, collection="g", embedder=emb, k=1),
        RunnableLambda(llm),
        model_name="m",
    )
    return qa, seen


def test_gpt_oss_style_citations_are_parsed_and_shown_as_brackets():
    qa, _ = _qa_scripted(["A bowler may bowl 4 overs【1†13.9.1】."])
    r = qa.ask("Max overs per bowler in a T20I?")
    assert [c.number for c in r.citations] == [1] and r.guard == ""
    assert r.answer == "A bowler may bowl 4 overs[1]."


def test_uncited_answer_is_retried_with_the_reason():
    qa, seen = _qa_scripted(["Four overs.", "Four overs [1]."])
    r = qa.ask("Max overs per bowler in a T20I?")
    assert r.guard == "retried" and "no citation" in r.guard_reason
    assert r.first_answer == "Four overs." and r.answer == "Four overs [1]."
    assert "no citation" in seen[1][-1].content and r.usage["total_tokens"] == 24


def test_number_not_in_cited_source_is_blocked_after_one_retry():
    qa, _ = _qa_scripted(["It was decided in 2019 [1].", "Still 2019 [1]."])
    r = qa.ask("How was the 2019 final decided?")
    assert r.guard == "blocked" and r.abstained and r.answer == NOT_COVERED
    assert "2019" in r.guard_reason and r.citations == []


def test_numbers_found_in_the_cited_source_pass():
    qa, seen = _qa_scripted(["No more than four (4) overs, clause 13.9.1 [1]."])
    r = qa.ask("Max overs per bowler in a T20I?")
    assert r.guard == "" and len(seen) == 1


def test_splits_are_fixed_disjoint_and_complete():
    from third_umpire.rag.evaluation.splits import make_splits

    files = {
        "original": [f"g{i:03d}" for i in range(70)],
        "chatgpt": [f"c{i:03d}" for i in range(100)],
        "unanswerable": [f"u{i:03d}" for i in range(30)],
    }
    a, b = make_splits(files), make_splits(files)
    assert a == b  # fixed seed
    sets = [set(a[k]) for k in ("pilot", "dev", "test")]
    assert not (sets[0] & sets[1]) and not (sets[1] & sets[2]) and not (sets[0] & sets[2])
    assert sum(len(x) for x in sets) == 200 and len(a["pilot"]) == 30
    assert len(a["dev"]) == 20 + 20 + 10 and "g000" in a["pilot"]


def test_v3_prompt_allows_one_related_line():
    from third_umpire.rag.generation import get_prompt

    text = get_prompt("grounded_v3").invoke({"question": "q", "sources": "s"}).to_string()
    assert "Related:" in text and "Include every condition" in text


def test_tidy_answer_drops_clause_brackets_and_uncited_related_line():
    from third_umpire.rag.generation.answer import tidy_answer

    srcs = [SOURCES[1]]
    assert tidy_answer("Four fielders [1][13.8.2].", srcs) == "Four fielders [1]."
    kept = "Not permitted [1].\n\nRelated: A no ball follows [1]."
    assert tidy_answer(kept, srcs) == kept
    assert tidy_answer("Not permitted [1].\n\nRelated: 21.3.1 thrown deliveries.", srcs) == (
        "Not permitted [1]."
    )
