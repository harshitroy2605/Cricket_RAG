"""Strategy: no re-ranking (the baseline). Keeps the retriever's order."""

from third_umpire.rag.reranking.base import Reranker, register


@register
class NoReranker(Reranker):
    strategy = "none"

    def compress_documents(self, documents, query, callbacks=None):
        return list(documents)[: self.top_n]
