"""Strategy: weighted score fusion (implemented here rather than in the database).

Runs dense and sparse searches separately, min-max normalises each list's scores to
0..1, and combines them: score = alpha * dense + (1 - alpha) * sparse.
`alpha` is a tunable knob (1.0 = pure dense, 0.0 = pure sparse), which is how many
production systems expose hybrid search (e.g. Weaviate's alpha parameter).
Written by hand to show what fusion does; compare with Qdrant's RRF/DBSF in hybrid.py.
"""

from langchain_core.documents import Document

from third_umpire.rag.indexing import DENSE, point_to_document
from third_umpire.rag.retrieval.base import QdrantRetriever, register


def _normalise(scores: dict) -> dict:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    return {i: (s - lo) / (hi - lo) if hi > lo else 1.0 for i, s in scores.items()}


@register
class WeightedFusionRetriever(QdrantRetriever):
    strategy = "weighted"
    alpha: float = 0.7
    sparse_vector: str = "bm25"
    prefetch_k: int = 50

    @classmethod
    def required_sparse(cls, params):
        return [params.get("sparse_vector", "bm25")]

    def _get_relevant_documents(self, query, *, run_manager, filter=None, k=None):
        common = {"limit": self.prefetch_k, "query_filter": filter, "with_vectors": self._vectors()}
        dense = self.client.query_points(
            self.collection, query=self.embedder.embed_query(query), using=DENSE, **common
        ).points
        sparse = self.client.query_points(
            self.collection,
            query=self.sparse[self.sparse_vector].encode_query(query),
            using=self.sparse_vector,
            **common,
        ).points
        by_id = {p.id: p for p in [*dense, *sparse]}
        d = _normalise({p.id: p.score for p in dense})
        s = _normalise({p.id: p.score for p in sparse})
        fused = {i: self.alpha * d.get(i, 0.0) + (1 - self.alpha) * s.get(i, 0.0) for i in by_id}
        ranked = sorted(fused, key=fused.get, reverse=True)[: k or self.k]
        docs: list[Document] = []
        for i in ranked:
            doc = point_to_document(by_id[i])
            doc.metadata["score"] = fused[i]
            docs.append(doc)
        return docs
