"""Sparse encoder batching: small SPLADE batches, original order preserved."""

from types import SimpleNamespace

import numpy as np

from third_umpire.rag.embedding.sparse import FastEmbedSparseEncoder


class RecordingModel:
    """Fake FastEmbed sparse model: vector index = text length; records batch size."""

    def __init__(self):
        self.batch_size = None

    def embed(self, texts, batch_size):
        self.batch_size = batch_size
        for t in texts:
            yield SimpleNamespace(indices=np.array([len(t)]), values=np.array([1.0]))


def encoder(name, model):
    enc = FastEmbedSparseEncoder(name)
    enc.__dict__["_model"] = model  # bypass the lazy download
    return enc


def test_splade_uses_small_batches_and_bm25_large():
    for name, expected in (("splade", 8), ("bm25", 256)):
        model = RecordingModel()
        encoder(name, model).encode_documents(["a", "bb"])
        assert model.batch_size == expected


def test_order_is_restored_after_length_sorting():
    texts = ["ccc", "a", "bbbbb", "dd"]
    vecs = encoder("splade", RecordingModel()).encode_documents(texts)
    assert [v.indices[0] for v in vecs] == [3, 1, 5, 2]
