"""Retrieval strategies behind one interface (LangChain BaseRetriever over Qdrant).

| name      | idea                                              | module      |
|-----------|---------------------------------------------------|-------------|
| dense     | embedding similarity                              | dense.py    |
| sparse    | BM25 (or SPLADE) term matching                    | sparse.py   |
| hybrid    | dense + sparse fused in Qdrant (RRF or DBSF)       | hybrid.py   |
| weighted  | dense + sparse, own min-max fusion with alpha      | weighted.py |
"""

from third_umpire.rag.retrieval import dense, hybrid, sparse, weighted  # noqa: F401  (registers)
from third_umpire.rag.retrieval.base import RETRIEVERS, QdrantRetriever, get_retriever
from third_umpire.rag.retrieval.filters import build_filter, detect_format, detect_test_variant

__all__ = [
    "RETRIEVERS",
    "QdrantRetriever",
    "build_filter",
    "detect_format",
    "detect_test_variant",
    "get_retriever",
]
