"""Re-rankers reorder candidates as designed (fake models, no downloads)."""

from langchain_core.documents import Document

from third_umpire.rag.reranking import RERANKERS, get_reranker


class AxisEmbedding:
    """2-D embeddings so similarities are easy to reason about."""

    def embed_query(self, text):
        return [1.0, 0.0]


def doc(text, vec):
    return Document(page_content=text, metadata={"doc_id": "x", "_dense": vec})


def test_all_strategies_registered():
    assert set(RERANKERS) == {"none", "mmr", "cross_encoder"}


def test_none_keeps_order_and_truncates():
    docs = [doc(str(i), [1, 0]) for i in range(5)]
    out = get_reranker("none", top_n=3).compress_documents(docs, "q")
    assert [d.page_content for d in out] == ["0", "1", "2"]


def test_mmr_demotes_near_duplicates():
    docs = [doc("a", [1.0, 0.0]), doc("a-copy", [0.99, 0.01]), doc("b", [0.7, 0.7])]
    out = get_reranker(
        "mmr", top_n=2, lambda_mult=0.3, embedder=AxisEmbedding()
    ).compress_documents(docs, "q")
    assert [d.page_content for d in out] == ["a", "b"]  # copy of "a" pushed out


def test_cross_encoder_reorders_by_score(fake_cross_encoder):
    docs = [doc("fielding positions", [1, 0]), doc("underarm bowling is not permitted", [1, 0])]
    out = get_reranker("cross_encoder", top_n=2, scorer=fake_cross_encoder).compress_documents(
        docs, "is underarm bowling permitted?"
    )
    assert out[0].page_content.startswith("underarm")
    assert out[0].metadata["rerank_score"] > out[1].metadata["rerank_score"]
