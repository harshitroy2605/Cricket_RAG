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


def label(doc: Document) -> str:
    m = doc.metadata
    clause = f"clause {m['section_id']}" if m.get("section_id") else "section"
    page = f", page {m['page_start']}" if m.get("page_start") else ""
    return f"{m.get('doc_title', m.get('doc_id', 'document'))}, {clause}{page}"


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
