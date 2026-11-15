"""Dense embeddings as a LangChain `Embeddings` component, backed by FastEmbed.

Why our own wrapper: the FastEmbed class in langchain-community is being retired
(langchain-community is sunset), and owning this ~20-line class lets us control
batching and model choice (and later swap in a fine-tuned model) while every
LangChain component (vector stores, retrievers) can still use it.

FastEmbed runs models with ONNX Runtime on CPU, so there is no PyTorch download.
BGE v1.5 models work without the query instruction prefix the older BGE needed.
"""

from __future__ import annotations

from functools import cached_property

from langchain_core.embeddings import Embeddings


class FastEmbedDense(Embeddings):
    def __init__(self, model_name: str, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding  # imported lazily: tests never load a model

        return TextEmbedding(model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()
