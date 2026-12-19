"""Turn retrieved chunks into the numbered sources the LLM reads.

Each source is labelled with its rule book, clause and page so the model can cite it and
the answer can be traced back. Long clauses are split into parts by the clause chunker;
with `expand_sections=True` the other parts of a retrieved clause are fetched from Qdrant
and joined in order, giving the model the whole clause (independent validation showed
some questions need more than one part, decision P5-4).
"""

from __future__ import annotations

from langchain_core.documents import Document
from qdrant_client import models

from third_umpire.rag.indexing import point_to_document


def book_name(meta: dict) -> str:
    """Short name of the rule book a chunk comes from: T20I, ODI, Test or Four-Day Test."""
    if meta.get("variant") == "four_day":
        return "Four-Day Test"
    fmt = (meta.get("formats") or ["?"])[0]
    return {"t20i": "T20I", "odi": "ODI", "test": "Test"}.get(fmt, fmt)


def label(doc: Document) -> str:
    m = doc.metadata
    clause = f"clause {m['section_id']}" if m.get("section_id") else "section"
    page = f", page {m['page_start']}" if m.get("page_start") else ""
    same = f" (identical text in: {', '.join(m['also_in'])})" if m.get("also_in") else ""
    return f"{m.get('doc_title', m.get('doc_id', 'document'))}, {clause}{page}{same}"


def clause_text(doc: Document) -> str:
    """Chunk text without its breadcrumb line, whitespace normalised: equal across books
    when the rule is the same."""
    return " ".join(doc.page_content.split("\n", 1)[-1].split())


def dedupe_across_books(docs: list[Document], k: int) -> list[Document]:
    """Keep each distinct clause text once (best-ranked copy) and note the other books
    that hold the identical text, so k sources hold k different passages (decision P6-9).

    Without this, a question that names no format gets the same clause from four books,
    which leaves only one or two distinct passages for the model.
    """
    kept: dict[str, Document] = {}
    for d in docs:
        key = clause_text(d)
        if key in kept:
            first = kept[key]
            name = book_name(d.metadata)
            if name != book_name(first.metadata) and name not in first.metadata["also_in"]:
                first.metadata["also_in"].append(name)
            continue
        if len(kept) < k:
            kept[key] = Document(
                page_content=d.page_content, metadata={**d.metadata, "also_in": []}
            )
    return list(kept.values())


def expand_section(doc: Document, client, collection: str) -> Document:
    """Replace one part of a split clause with the whole clause, in part order."""
    m = doc.metadata
    if not m.get("n_parts") or m["n_parts"] <= 1:
        return doc
    flt = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.doc_id", match=models.MatchValue(value=m["doc_id"])
            ),
            models.FieldCondition(
                key="metadata.section_id", match=models.MatchValue(value=m["section_id"])
            ),
        ]
    )
    points, _ = client.scroll(collection, scroll_filter=flt, limit=50)
    parts = sorted((point_to_document(p) for p in points), key=lambda d: d.metadata.get("part", 0))
    if not parts:
        return doc
    text = "\n".join(p.page_content for p in parts)
    return Document(page_content=text, metadata={**m, "expanded_parts": len(parts)})


def format_sources(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {label(d)}\n{d.page_content}" for i, d in enumerate(docs, 1))
