"""Strategy: cross-encoder re-ranking (FastEmbed ONNX models, CPU).

A bi-encoder (the embedding model) encodes question and chunk separately and compares
vectors: fast, but the two never "see" each other. A cross-encoder reads the question
and the chunk TOGETHER and outputs one relevance score, which is far more accurate
but too slow to run over the whole corpus. Hence two stages: retrieve ~20 candidates
cheaply, then re-score only those with the cross-encoder.
Models compared (set in YAML): ms-marco MiniLM L-6 / L-12, Jina v1 turbo, BGE reranker base.
"""

from functools import cached_property

from third_umpire.rag.reranking.base import Reranker, register


@register
class CrossEncoderReranker(Reranker):
    strategy = "cross_encoder"
    model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    scorer: object = None  # injected in tests; otherwise loaded lazily

    @cached_property
    def _scorer(self):
        if self.scorer is not None:
            return self.scorer
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=self.model)

    def compress_documents(self, documents, query, callbacks=None):
        docs = list(documents)
        if not docs:
            return []
        scores = list(self._scorer.rerank(query, [d.page_content for d in docs]))
        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order[: self.top_n]:
            docs[i].metadata["rerank_score"] = float(scores[i])
            out.append(docs[i])
        return out
