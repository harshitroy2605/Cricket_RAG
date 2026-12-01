"""Five-day vs four-day Test filtering (decision P5-1)."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from third_umpire.rag.indexing import ensure_index, get_client
from third_umpire.rag.retrieval import build_filter, detect_test_variant, get_retriever


@pytest.mark.parametrize(
    "question,expected",
    [
        ("How many overs in a day of a five-day Test?", "five_day"),
        ("Minimum overs in a 5-day Test match?", "five_day"),
        ("What lead enforces the follow-on in a four-day Test?", "four_day"),
        ("4 day test hours of play", "four_day"),
        ("How long is the pitch in a Test?", None),
        ("How do five-day and four-day Tests differ on overs?", None),
    ],
)
def test_detects_which_test_variant_a_question_names(question, expected):
    assert detect_test_variant(question) == expected


def test_no_filter_without_format_or_variant():
    assert build_filter(None) is None
    assert build_filter("t20i", "four_day").must_not is None  # variants only apply to Tests


@pytest.fixture
def two_test_documents():
    docs = [
        Document(
            page_content="A minimum of 90 overs shall be bowled in the day.",
            metadata={"doc_id": "test5", "formats": ["test"], "variant": None},
        ),
        Document(
            page_content="A minimum of 98 overs shall be bowled in the day.",
            metadata={"doc_id": "test4", "formats": ["test"], "variant": "four_day"},
        ),
        Document(
            page_content="Each bowler may bowl a maximum of 10 overs.",
            metadata={"doc_id": "odi", "formats": ["odi"], "variant": None},
        ),
    ]
    client, emb = get_client(":memory:"), DeterministicFakeEmbedding(size=16)
    ensure_index(client, "t", docs, emb, {})
    return get_retriever("dense", client=client, collection="t", embedder=emb)


@pytest.mark.parametrize(
    "variant,expected",
    [
        (None, {"test5", "test4"}),
        ("five_day", {"test5"}),
        ("four_day", {"test4"}),
    ],
)
def test_variant_filter_selects_the_right_rule_book(two_test_documents, variant, expected):
    docs = two_test_documents.invoke("overs in a day", filter=build_filter("test", variant), k=5)
    assert {d.metadata["doc_id"] for d in docs} == expected
