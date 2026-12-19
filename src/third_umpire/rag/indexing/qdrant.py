"""Qdrant indexes for the RAG components.

One collection per (chunking strategy, embedding model, sparse encoders) combination.
Each point holds:
- a named dense vector "dense"                      -> semantic similarity
- optional named sparse vectors ("bm25", "splade")  -> keyword-style matching
- the payload: chunk text + metadata                -> filters and citations

Collections are cached by a fingerprint of their configuration, so the retrieval and
re-ranking experiments reuse one index instead of re-embedding for every variant.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from third_umpire.config import get_settings
from third_umpire.rag.embedding.sparse import USES_IDF

DENSE = "dense"
PAYLOAD_INDEXES = {
    "metadata.doc_id": models.PayloadSchemaType.KEYWORD,
    "metadata.formats": models.PayloadSchemaType.KEYWORD,
    "metadata.variant": models.PayloadSchemaType.KEYWORD,
    "metadata.gender": models.PayloadSchemaType.KEYWORD,
}


def get_client(location: str | None = None) -> QdrantClient:
    """location=':memory:' runs Qdrant inside the process (tests). Otherwise the on-disk
    index at TU_QDRANT_PATH (production container) or the Qdrant server (development)."""
    if location:
        return QdrantClient(location=location)
    s = get_settings()
    if s.qdrant_path:
        return QdrantClient(path=str(s.qdrant_path))
    return QdrantClient(url=s.qdrant_url)


def collection_name(chunker: dict, embedder: dict, sparse: list[str]) -> str:
    """Readable prefix + short fingerprint of everything that changes the vectors."""
    key = json.dumps({"c": chunker, "e": embedder, "s": sorted(sparse)}, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    model = embedder["model"].split("/")[-1].lower().replace(".", "")
    return f"{chunker['name']}__{model}__{digest}"


@dataclass
class IndexStats:
    name: str
    points: int
    seconds: float
    reused: bool


def ensure_index(
    client: QdrantClient,
    name: str,
    chunks: list[Document],
    embedder,
    sparse_encoders: dict,
    rebuild: bool = False,
    batch: int = 256,
) -> IndexStats:
    """Create and fill the collection unless an identical one already exists."""
    if client.collection_exists(name) and not rebuild:
        return IndexStats(name, client.count(name).count, 0.0, True)

    t0 = time.perf_counter()
    texts = [c.page_content for c in chunks]
    dense = embedder.embed_documents(texts)
    sparse = {n: enc.encode_documents(texts) for n, enc in sparse_encoders.items()}

    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE: models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            n: models.SparseVectorParams(modifier=models.Modifier.IDF if n in USES_IDF else None)
            for n in sparse_encoders
        },
    )
    points = [
        models.PointStruct(
            id=i,
            vector={DENSE: dense[i], **{n: vecs[i] for n, vecs in sparse.items()}},
            payload={"text": c.page_content, "metadata": c.metadata},
        )
        for i, c in enumerate(chunks)
    ]
    for start in range(0, len(points), batch):
        client.upsert(name, points[start : start + batch])
    if not _is_local(client):  # payload indexes exist only on a Qdrant server
        for field_name, schema in PAYLOAD_INDEXES.items():
            client.create_payload_index(name, field_name=field_name, field_schema=schema)
    return IndexStats(name, len(points), round(time.perf_counter() - t0, 2), False)


def _is_local(client: QdrantClient) -> bool:
    return type(client._client).__name__ == "QdrantLocal"


def format_filter(fmt: str | None) -> models.Filter | None:
    """Only chunks from documents that apply to this format (e.g. 't20i')."""
    if not fmt:
        return None
    return models.Filter(
        must=[models.FieldCondition(key="metadata.formats", match=models.MatchValue(value=fmt))]
    )


def point_to_document(p) -> Document:
    meta = {**p.payload["metadata"], "score": getattr(p, "score", None)}  # scroll records have none
    if p.vector:
        meta["_dense"] = p.vector.get(DENSE) if isinstance(p.vector, dict) else p.vector
    return Document(page_content=p.payload["text"], metadata=meta)
