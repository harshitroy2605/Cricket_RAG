"""Re-ranking strategies behind one interface (LangChain BaseDocumentCompressor).

| name           | idea                                               | module           |
|----------------|----------------------------------------------------|------------------|
| none           | keep the retriever's order (baseline)              | identity.py      |
| mmr            | relevance minus redundancy (diversity)             | mmr.py           |
| cross_encoder  | re-score question+chunk pairs with a cross-encoder | cross_encoder.py |
"""

from third_umpire.rag.reranking import cross_encoder, identity, mmr  # noqa: F401  (registers)
from third_umpire.rag.reranking.base import RERANKERS, Reranker, get_reranker

__all__ = ["RERANKERS", "Reranker", "get_reranker"]
