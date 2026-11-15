"""Unit tests for the structure-aware splitter on a small synthetic rule book.

Synthetic text reproduces the quirks found in the real ICC PDFs (tabs after clause
numbers, titles on the next line, wrapped upper-case titles, appendices that restart
numbering, page markers), so tests run in CI without the PDFs.
"""

from langchain_core.documents import Document

from third_umpire.rag.chunking.clause import ClauseTextSplitter
from third_umpire.rag.loading import clean_page

SAMPLE = "\n".join(
    [
        "<<<PAGE 2>>>",
        "PREAMBLE –  ",
        "THE SPIRIT OF CRICKET",
        "Respect is central to the Spirit of Cricket.",
        "<<<PAGE 4>>>",
        "1\t",
        "THE PLAYERS",
        "1.1\t",
        "Number of players",
        "A match is played between two sides, each of 11 players.",
        "9\t PREPARATION AND MAINTENANCE OF",
        "THE PLAYING AREA",
        "9.1\t",
        "Rolling",
        "The pitch shall not be rolled during the match.",
        "21\t NO BALL",
        "21.1\t",
        "Mode of delivery",
        "21.1.1\t",
        "Underarm bowling shall not be permitted.",
        "<<<PAGE 36>>>",
        "21.1.2\t",
        "The umpire shall call No ball.",
        "APPENDIX D: DECISION  ",
        "REVIEW SYSTEM (DRS)",
        "4\t",
        "INTERPRETATION",
        "4.1\t",
        "When using a replay to determine the moment",
        "(as per clause 29.1), the third umpire shall decide.",
    ]
)


def chunks(max_chars=1500):
    doc = Document(page_content=SAMPLE, metadata={"doc_title": "Test PC", "doc_id": "t"})
    return ClauseTextSplitter(max_chars=max_chars).split_documents([doc])


def by_id(cs):
    return {c.metadata["section_id"]: c for c in cs}


def test_sections_detected():
    ids = [c.metadata["section_id"] for c in chunks()]
    assert ids == ["preamble", "1.1", "9.1", "21.1", "D.4.1"]


def test_breadcrumb_and_titles():
    c = by_id(chunks())
    assert c["21.1"].page_content.startswith("Test PC > 21 No Ball > 21.1 Mode of delivery")
    # wrapped upper-case title is joined; acronyms keep their capitals
    assert "9 Preparation And Maintenance Of The Playing Area" in c["9.1"].metadata["breadcrumb"]
    assert "(DRS)" in c["D.4.1"].metadata["breadcrumb"]


def test_sentence_is_not_mistaken_for_title():
    c = by_id(chunks())["D.4.1"]
    assert c.metadata["section_title"] == ""
    assert "When using a replay" in c.page_content


def test_deeper_levels_stay_in_parent_chunk_with_pages():
    c = by_id(chunks())["21.1"]
    assert "21.1.1" in c.page_content and "21.1.2" in c.page_content
    assert (c.metadata["page_start"], c.metadata["page_end"]) == (4, 36)
    assert c.metadata["clause"] == "21"


def test_metadata_is_inherited():
    assert all(c.metadata["doc_id"] == "t" for c in chunks())


def test_long_sections_are_split_into_parts():
    cs = [c for c in chunks(max_chars=60) if c.metadata["section_id"] == "21.1"]
    assert len(cs) >= 2
    assert all(c.metadata["n_parts"] == len(cs) for c in cs)


def test_clean_page_removes_footer_and_odd_characters():
    raw = "Text with\xa0spaces\nICC MEN'S TWENTY20 INTERNATIONAL PLAYING CONDITIONS\n31\n"
    assert clean_page(raw) == "Text with spaces"
