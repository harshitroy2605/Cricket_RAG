"""Re-ranker interface and registry.

A re-ranker takes the retriever's candidates (e.g. top 20) and reorders them, keeping
the best `top_n`. Each strategy is a LangChain `BaseDocumentCompressor`, the interface
LangChain uses for re-rankers (pluggable into ContextualCompressionRetriever).
"""

from __future__ import annotations

from typing import Any, ClassVar

from langchain_core.documents.compressor import BaseDocumentCompressor
from pydantic import ConfigDict

RERANKERS: dict[str, type[Reranker]] = {}


def register(cls):
    RERANKERS[cls.strategy] = cls
    return cls


def get_reranker(name: str, **kwargs) -> Reranker:
    if name not in RERANKERS:
        raise KeyError(f"unknown reranker '{name}'; available: {sorted(RERANKERS)}")
    return RERANKERS[name](**kwargs)


class Reranker(BaseDocumentCompressor):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    strategy: ClassVar[str]
    needs_vectors: ClassVar[bool] = False  # candidates must carry dense vectors (MMR)

    top_n: int = 10
    embedder: Any = None
