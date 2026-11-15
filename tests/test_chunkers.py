"""Every chunking strategy, tested offline through the common Chunker interface."""

import pytest

from third_umpire.rag.chunking import CHUNKERS, get_chunker

STRATEGIES = ["clause", "fixed_token", "markdown_header", "parent_child", "recursive", "semantic"]


def test_all_six_strategies_registered(offline):
    assert set(CHUNKERS) == set(STRATEGIES) == set(offline)


@pytest.mark.parametrize("name", STRATEGIES)
def test_metadata_contract(name, t20i_doc, synthetic_source, offline):
    chunks = get_chunker(name, **offline[name]).chunk(t20i_doc)
    assert chunks
    for i, c in enumerate(chunks):
        assert c.page_content.strip()
        assert c.metadata["doc_id"] == t20i_doc.id
        assert c.metadata["formats"] == ["t20i"]
        assert (c.metadata["strategy"], c.metadata["chunk_index"]) == (name, i)


def test_fixed_token_respects_size_and_overlap(t20i_doc, synthetic_source, offline):
    chunks = get_chunker("fixed_token", **offline["fixed_token"]).chunk(t20i_doc)
    assert all(len(c.page_content.split()) <= 40 for c in chunks)
    # the last 5 words of one chunk start the next one
    assert chunks[0].page_content.split()[-5:] == chunks[1].page_content.split()[:5]


def test_markdown_header_keeps_heading_metadata(t20i_doc, offline):
    chunks = get_chunker("markdown_header", **offline["markdown_header"]).chunk(t20i_doc)
    underarm = next(c for c in chunks if "Underarm" in c.page_content)
    assert underarm.metadata["h1"] == "21 NO BALL"
    assert underarm.metadata["h2"] == "21.1 Mode of delivery"
    assert "**" not in underarm.page_content


def test_semantic_respects_max_chars(t20i_doc, synthetic_source, offline):
    chunks = get_chunker("semantic", **offline["semantic"]).chunk(t20i_doc)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 400 + 120 for c in chunks)  # one sentence may overflow


def test_parent_child_children_point_to_parent(t20i_doc, synthetic_source, offline):
    chunker = get_chunker("parent_child", **offline["parent_child"])
    assert chunker.returns == "parent"
    for c in chunker.chunk(t20i_doc):
        assert c.page_content in c.metadata["parent_text"]
        assert len(c.metadata["parent_id"]) == 16


def test_unknown_strategy_is_a_clear_error():
    with pytest.raises(KeyError, match="available"):
        get_chunker("magic")
