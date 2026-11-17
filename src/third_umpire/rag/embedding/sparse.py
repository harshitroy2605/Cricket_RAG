"""Sparse (keyword-style) encoders for Qdrant sparse vectors, backed by FastEmbed.

- bm25:   classic term-frequency vectors; Qdrant applies IDF at query time
          (collection created with the IDF modifier). Exact-term matching.
- splade: a neural model that predicts weighted terms, including related words not in
          the text ("learned sparse"). Keyword precision plus some synonym recall.
"""

from __future__ import annotations

from functools import cached_property

from qdrant_client import models

SPARSE_MODELS = {"bm25": "Qdrant/bm25", "splade": "prithivida/Splade_PP_en_v1"}

# SPLADE scores every vocabulary term for every token: its working memory per batch is
# batch x tokens x 30,522 x 4 bytes. FastEmbed's default batch of 256 at ~400 tokens needs
# 12.4 GB (measured failure, 18 Nov 2026); a batch of 8 at the 512-token cap needs 0.5 GB.
# BM25 is plain term counting, so large batches are fine.
BATCH_SIZES = {"bm25": 256, "splade": 8}
USES_IDF = {"bm25"}  # these need Qdrant's IDF modifier on the collection


class FastEmbedSparseEncoder:
    def __init__(self, name: str, batch_size: int | None = None):
        if name not in SPARSE_MODELS:
            raise KeyError(f"unknown sparse model '{name}'; available: {sorted(SPARSE_MODELS)}")
        self.name = name
        self.batch_size = batch_size or BATCH_SIZES[name]

    @cached_property
    def _model(self):
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name=SPARSE_MODELS[self.name])

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        # length-sorted batches pad to similar lengths (less memory and compute);
        # results are put back in the original order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[models.SparseVector | None] = [None] * len(texts)
        embedded = self._model.embed([texts[i] for i in order], batch_size=self.batch_size)
        for i, e in zip(order, embedded, strict=True):
            out[i] = models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
        return out

    def encode_query(self, text: str) -> models.SparseVector:
        e = next(iter(self._model.query_embed(text)))
        return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
