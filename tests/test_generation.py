"""The answer chain, offline: in-memory Qdrant, fake embeddings, a fake LLM."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, get_buffer_string
from langchain_core.runnables import RunnableLambda

from third_umpire.config import Settings
from third_umpire.rag.generation import NOT_COVERED, RulesQA, get_prompt
from third_umpire.rag.generation import answer as answer_module
from third_umpire.rag.generation.context import expand_section
from third_umpire.rag.indexing import ensure_index, get_client
from third_umpire.rag.retrieval import detect_format, get_retriever


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Can a bowler bowl underarm in a T20I?", "t20i"),
        ("How many powerplays in a T20 International?", "t20i"),
        ("Max overs per bowler in an ODI?", "odi"),
        ("Is there a follow-on in one-day internationals?", "odi"),
        ("How long is lunch in a Test match?", "test"),
        ("Minimum overs on day 2 of a five-day game?", "test"),
        ("How do umpires test the ball's shape?", None),  # the verb, not the format
        ("Do T20Is and ODIs use the same ball?", None),  # two formats: search all
        ("When is a batter out hit wicket?", None),
    ],
)
def test_format_detection(question, expected):
    assert detect_format(question) == expected


def meta(doc_id, fmt, variant=None, section="21.1", part=1, n_parts=1):
    return {
        "doc_id": doc_id,
        "doc_title": doc_id.upper(),
        "formats": [fmt],
        "variant": variant,
        "section_id": section,
        "page_start": 7,
        "part": part,
        "n_parts": n_parts,
        "breadcrumb": f"{doc_id} > {section}",
    }


DOCS = [
    Document(page_content="Underarm bowling shall not be permitted.", metadata=meta("t20", "t20i")),
    Document(
        page_content="A minimum of 90 overs shall be bowled in the day.",
        metadata=meta("test5", "test", section="16.1"),
    ),
    Document(
        page_content="A minimum of 98 overs shall be bowled in the day.",
        metadata=meta("test4", "test", "four_day", section="16.1"),
    ),
    Document(
        page_content="Part one of a long clause.",
        metadata=meta("odi", "odi", section="41.1", part=1, n_parts=2),
    ),
    Document(
        page_content="Part two of a long clause.",
        metadata=meta("odi", "odi", section="41.1", part=2, n_parts=2),
    ),
]


@pytest.fixture
def index():
    client, emb = get_client(":memory:"), DeterministicFakeEmbedding(size=16)
    ensure_index(client, "t", DOCS, emb, {})
    return client, get_retriever("dense", client=client, collection="t", embedder=emb)


def qa_with(index, reply, seen=None, **kw):
    client, retriever = index

    def fake_llm(prompt_value):
        if seen is not None:
            seen.append(get_buffer_string(prompt_value))
        return AIMessage(content=reply)

    return RulesQA(retriever, RunnableLambda(fake_llm), client=client, collection="t", **kw)


def test_citations_are_mapped_to_sources_and_bad_ones_flagged(index):
    r = qa_with(index, "Underarm bowling is not permitted [1]. See also [9].").ask(
        "Can you bowl underarm in a T20I?"
    )
    assert r.format == "t20i"
    assert [c.number for c in r.citations] == [1] and r.citations[0].doc_id == "t20"
    assert r.invalid_citations == [9] and not r.abstained


def test_abstention_is_detected(index):
    r = qa_with(index, NOT_COVERED).ask("Who won the 2011 World Cup?")
    assert r.abstained and r.citations == []


def test_variant_and_format_filters_reach_retrieval(index):
    five = qa_with(index, "90 overs [1].").ask("How many overs in a day of a five-day Test?")
    four = qa_with(index, "98 overs [1].").ask("How many overs in a day of a four-day Test?")
    assert {d.metadata["doc_id"] for d in five.sources} == {"test5"}
    assert {d.metadata["doc_id"] for d in four.sources} == {"test4"}
    assert five.variant == "five_day" and four.variant == "four_day"


def test_prompt_contains_numbered_labelled_sources_and_rules(index):
    seen = []
    qa_with(index, "x [1]", seen).ask("Can you bowl underarm in a T20I?")
    prompt = seen[0]
    assert "[1] T20, clause 21.1, page 7" in prompt
    assert NOT_COVERED in prompt and "Use ONLY the numbered sources" in prompt
    assert "no markdown" in prompt


def test_expand_sections_joins_all_parts_in_order(index):
    client, _ = index
    part2 = DOCS[4]
    whole = expand_section(part2, client, "t")
    assert whole.page_content == "Part one of a long clause.\nPart two of a long clause."
    assert whole.metadata["expanded_parts"] == 2
    assert expand_section(DOCS[0], client, "t") is DOCS[0]  # single-part clause unchanged


def test_unknown_prompt_and_missing_key_and_missing_index_fail_clearly(monkeypatch):
    with pytest.raises(KeyError):
        get_prompt("nope")
    monkeypatch.setattr(
        answer_module, "get_settings", lambda: Settings(groq_api_key=None, _env_file=None)
    )
    with pytest.raises(RuntimeError, match="TU_GROQ_API_KEY"):
        answer_module.get_llm()
    with pytest.raises(RuntimeError, match="not found"):
        RulesQA.from_config(llm=object(), client=get_client(":memory:"))


def test_identical_clauses_from_several_books_are_merged():
    from third_umpire.rag.generation.context import dedupe_across_books, label

    def d(doc_id, fmt, text, variant=None):
        return Document(
            page_content=f"{doc_id} > 22 Wide\n\n{text}",
            metadata={**meta(doc_id, fmt, variant, section="22.2")},
        )

    docs = [
        d("odi", "odi", "Wide rule text."),
        d("t20", "t20i", "Wide  rule\ntext."),
        d("test4", "test", "Wide rule text.", "four_day"),
        d("odi", "odi", "Other rule."),
        d("t20", "t20i", "Third rule."),
    ]
    out = dedupe_across_books(docs, k=2)
    assert len(out) == 2 and out[0].metadata["also_in"] == ["T20I", "Four-Day Test"]
    assert "identical text in: T20I, Four-Day Test" in label(out[0])
    assert docs[0].metadata.get("also_in") is None  # inputs are not modified


def test_dedupe_fills_k_with_distinct_passages(index):
    client, retriever = index
    qa = RulesQA(
        retriever,
        RunnableLambda(lambda m: AIMessage(content="x [1]")),
        client=client,
        collection="t",
        k=3,
        dedupe=True,
    )
    docs = qa.retrieve("overs in a day", "test", None)
    assert len({d.page_content for d in docs}) == len(docs)
