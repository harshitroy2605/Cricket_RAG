"""Embedding components: dense models (LangChain `Embeddings`) and sparse encoders."""

from third_umpire.rag.embedding.fastembed_dense import FastEmbedDense
from third_umpire.rag.embedding.presets import PREFIXES
from third_umpire.rag.embedding.sparse import FastEmbedSparseEncoder


def get_embedder(model: str, **overrides) -> FastEmbedDense:
    """Dense embedder with the model's known prefixes unless overridden."""
    query_prefix, document_prefix = PREFIXES.get(model, ("", ""))
    params = {"query_prefix": query_prefix, "document_prefix": document_prefix, **overrides}
    return FastEmbedDense(model, **params)


__all__ = ["FastEmbedDense", "FastEmbedSparseEncoder", "PREFIXES", "get_embedder"]
