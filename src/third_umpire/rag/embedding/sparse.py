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
USES_IDF = {"bm25"}  # these need Qdrant's IDF modifier on the collection


class FastEmbedSparseEncoder:
    def __init__(self, name: str):
        if name not in SPARSE_MODELS:
            raise KeyError(f"unknown sparse model '{name}'; available: {sorted(SPARSE_MODELS)}")
        self.name = name

    @cached_property
    def _model(self):
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name=SPARSE_MODELS[self.name])

    def encode_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._model.embed(texts)
        ]

    def encode_query(self, text: str) -> models.SparseVector:
        e = next(iter(self._model.query_embed(text)))
        return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
