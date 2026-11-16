"""Strategy: sparse retrieval (BM25, or SPLADE learned sparse).

BM25 scores chunks by shared terms, weighting rare terms higher (IDF). It excels at
exact tokens ("21.18", "free hit", "four (4) overs") and fails on paraphrases.
SPLADE adds learned term weights and related terms, recovering some paraphrases.
"""

from third_umpire.rag.indexing import point_to_document
from third_umpire.rag.retrieval.base import QdrantRetriever, register


@register
class SparseRetriever(QdrantRetriever):
    strategy = "sparse"
    vector: str = "bm25"

    @classmethod
    def required_sparse(cls, params):
        return [params.get("vector", "bm25")]

    def _get_relevant_documents(self, query, *, run_manager, filter=None, k=None):
        points = self.client.query_points(
            self.collection,
            query=self.sparse[self.vector].encode_query(query),
            using=self.vector,
            limit=k or self.k,
            query_filter=filter,
            with_vectors=self._vectors(),
        ).points
        return [point_to_document(p) for p in points]
