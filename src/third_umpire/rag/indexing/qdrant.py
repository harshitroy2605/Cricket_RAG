"""Qdrant collections for the RAG components.

One collection per configuration (e.g. `chunk_recursive`), so strategies are
compared on identical infrastructure. A collection stores per chunk:
- a dense vector (BGE-small, 384 dims)      -> semantic similarity
- optionally a sparse BM25 vector (hybrid)  -> exact keyword matches (Phase 4)
- the payload: chunk text + metadata        -> filters and citations
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import models

from third_umpire.config import get_settings

# metadata fields used in filters; indexing them keeps filtered search fast
PAYLOAD_INDEXES = {
    "metadata.doc_id": models.PayloadSchemaType.KEYWORD,
    "metadata.formats": models.PayloadSchemaType.KEYWORD,
    "metadata.gender": models.PayloadSchemaType.KEYWORD,
    "metadata.strategy": models.PayloadSchemaType.KEYWORD,
}


def build_collection(
    docs,
    collection: str,
    embedding: Embeddings,
    mode: str = "dense",
    location: str | None = None,
    sparse=None,
) -> QdrantVectorStore:
    """(Re)create a collection. location=':memory:' runs Qdrant in-process (tests)."""
    target = {"location": location} if location else {"url": get_settings().qdrant_url}
    kwargs = {}
    if mode == "hybrid":
        kwargs = {
            "sparse_embedding": sparse or FastEmbedSparse(model_name=get_settings().sparse_model),
            "retrieval_mode": RetrievalMode.HYBRID,
        }
    store = QdrantVectorStore.from_documents(
        docs,
        embedding=embedding,
        collection_name=collection,
        force_recreate=True,
        **kwargs,
        **target,
    )
    if not location:  # payload indexes exist only on a Qdrant server, not in-process
        for field_name, schema in PAYLOAD_INDEXES.items():
            store.client.create_payload_index(
                collection, field_name=field_name, field_schema=schema
            )
    return store


def format_filter(fmt: str) -> models.Filter:
    """Only chunks from documents that apply to this format (e.g. 't20i')."""
    return models.Filter(
        must=[models.FieldCondition(key="metadata.formats", match=models.MatchValue(value=fmt))]
    )
