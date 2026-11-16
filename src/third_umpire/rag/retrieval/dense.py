"""Strategy: dense retrieval (semantic similarity of embeddings).

Finds chunks whose meaning is close to the question even with different words
("ball hits the pad" ~ "leg before wicket"). Weak on exact identifiers and numbers.
"""

from third_umpire.rag.indexing import DENSE, point_to_document
from third_umpire.rag.retrieval.base import QdrantRetriever, register


@register
class DenseRetriever(QdrantRetriever):
    strategy = "dense"

    def _get_relevant_documents(self, query, *, run_manager, filter=None, k=None):
        points = self.client.query_points(
            self.collection,
            query=self.embedder.embed_query(query),
            using=DENSE,
            limit=k or self.k,
            query_filter=filter,
            with_vectors=self._vectors(),
        ).points
        return [point_to_document(p) for p in points]
