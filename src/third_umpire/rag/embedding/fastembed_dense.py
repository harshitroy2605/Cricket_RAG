"""Dense embeddings as a LangChain `Embeddings` component, backed by FastEmbed (ONNX, CPU).

Two details that change retrieval quality and are easy to miss:
1. Instruction prefixes. Some models were trained with a prefix on queries and/or
   documents (nomic: "search_query: " / "search_document: "; snowflake arctic:
   "Represent this sentence for searching relevant passages: " on queries).
   FastEmbed does not add them, so this wrapper does (see presets.py).
2. Length-sorted batches. A batch is padded to its longest text, so mixing short and
   long chunks wastes compute. Sorting by length before embedding (and restoring the
   original order afterwards) makes indexing faster with identical vectors.
"""

from __future__ import annotations

from functools import cached_property

from langchain_core.embeddings import Embeddings


class FastEmbedDense(Embeddings):
    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 64,
        sort_by_length: bool = True,
    ):
        self.model_name = model_name
        self.query_prefix, self.document_prefix = query_prefix, document_prefix
        self.batch_size, self.sort_by_length = batch_size, sort_by_length

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding  # lazy: tests never download a model

        return TextEmbedding(model_name=self.model_name)

    @cached_property
    def dimension(self) -> int:
        return len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = [self.document_prefix + t for t in texts]
        order = (
            sorted(range(len(texts)), key=lambda i: len(texts[i]))
            if self.sort_by_length
            else list(range(len(texts)))
        )
        vectors = self._model.embed([texts[i] for i in order], batch_size=self.batch_size)
        out: list[list[float]] = [[] for _ in texts]
        for i, v in zip(order, vectors, strict=True):
            out[i] = v.tolist()
        return out

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self.query_prefix + text]))).tolist()
