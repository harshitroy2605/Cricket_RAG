"""Retriever interface and registry.

Every strategy is a LangChain `BaseRetriever` over one Qdrant collection, so it plugs
into any LangChain chain or LangGraph node: `retriever.invoke(question, filter=..., k=...)`.
Runtime dependencies (client, collection, embedder, sparse encoders) are injected by
the runner; strategy settings (`alpha`, `fusion`, ...) come from the experiment YAML.
"""

from __future__ import annotations

from typing import Any, ClassVar

from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

RETRIEVERS: dict[str, type[QdrantRetriever]] = {}


def register(cls):
    RETRIEVERS[cls.strategy] = cls
    return cls


def get_retriever(name: str, **kwargs) -> QdrantRetriever:
    if name not in RETRIEVERS:
        raise KeyError(f"unknown retriever '{name}'; available: {sorted(RETRIEVERS)}")
    return RETRIEVERS[name](**kwargs)


class QdrantRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    strategy: ClassVar[str]  # registry key (`name` is taken by LangChain Runnable)

    client: Any
    collection: str
    embedder: Any = None
    sparse: dict = {}  # name -> FastEmbedSparseEncoder
    k: int = 10
    with_vectors: bool = False  # return dense vectors (needed by MMR re-ranking)

    @classmethod
    def required_sparse(cls, params: dict) -> list[str]:
        """Sparse vector types this strategy needs in the index."""
        return []

    def _vectors(self):
        from third_umpire.rag.indexing import DENSE

        return [DENSE] if self.with_vectors else False
