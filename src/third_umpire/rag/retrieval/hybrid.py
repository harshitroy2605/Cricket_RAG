"""Strategy: hybrid retrieval fused inside Qdrant (dense + sparse).

Runs a dense and a sparse search (each `prefetch_k` deep) and merges the two ranked
lists server-side:
- RRF (reciprocal rank fusion): score = sum 1/(60 + rank). Uses ranks only, so the
  two score scales never need to be comparable. The common default.
- DBSF (distribution-based score fusion): normalises each list's scores by their
  mean and spread, then sums. Uses score magnitudes, not just order.
"""

from qdrant_client import models

from third_umpire.rag.indexing import DENSE, point_to_document
from third_umpire.rag.retrieval.base import QdrantRetriever, register


@register
class HybridRetriever(QdrantRetriever):
    strategy = "hybrid"
    fusion: str = "rrf"
    sparse_vector: str = "bm25"
    prefetch_k: int = 50

    @classmethod
    def required_sparse(cls, params):
        return [params.get("sparse_vector", "bm25")]

    def _get_relevant_documents(self, query, *, run_manager, filter=None, k=None):
        fusion = {"rrf": models.Fusion.RRF, "dbsf": models.Fusion.DBSF}[self.fusion]
        points = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(
                    query=self.embedder.embed_query(query),
                    using=DENSE,
                    limit=self.prefetch_k,
                    filter=filter,
                ),
                models.Prefetch(
                    query=self.sparse[self.sparse_vector].encode_query(query),
                    using=self.sparse_vector,
                    limit=self.prefetch_k,
                    filter=filter,
                ),
            ],
            query=models.FusionQuery(fusion=fusion),
            limit=k or self.k,
            with_vectors=self._vectors(),
        ).points
        return [point_to_document(p) for p in points]
