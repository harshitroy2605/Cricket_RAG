"""Every retriever and the index cache, on an in-memory Qdrant with fake models."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from third_umpire.rag.indexing import collection_name, ensure_index, format_filter, get_client
from third_umpire.rag.retrieval import RETRIEVERS, get_retriever

DOCS = [
    Document(
        page_content="Underarm bowling shall not be permitted.",
        metadata={"doc_id": "t20i", "formats": ["t20i"]},
    ),
    Document(
        page_content="Each side has 11 players, one of whom shall be captain.",
        metadata={"doc_id": "t20i", "formats": ["t20i"]},
    ),
    Document(
        page_content="A bowler may bowl a maximum of ten overs in the innings.",
        metadata={"doc_id": "odi", "formats": ["odi"]},
    ),
]


@pytest.fixture
def index(fake_sparse):
    client = get_client(":memory:")
    emb = DeterministicFakeEmbedding(size=16)
    sparse = {"bm25": fake_sparse("bm25"), "splade": fake_sparse("splade")}
    ensure_index(client, "t", DOCS, emb, sparse)
    return client, emb, sparse


def test_all_strategies_registered():
    assert set(RETRIEVERS) == {"dense", "sparse", "hybrid", "weighted"}


@pytest.mark.parametrize(
    "name,params",
    [
        ("dense", {}),
        ("sparse", {"vector": "bm25"}),
        ("sparse", {"vector": "splade"}),
        ("hybrid", {"fusion": "rrf"}),
        ("hybrid", {"fusion": "dbsf"}),
        ("weighted", {"alpha": 0.3}),
    ],
)
def test_retrievers_return_filtered_documents(index, name, params):
    client, emb, sparse = index
    r = get_retriever(name, client=client, collection="t", embedder=emb, sparse=sparse, **params)
    docs = r.invoke("Is underarm bowling permitted?", filter=format_filter("t20i"), k=5)
    assert docs and all(d.metadata["doc_id"] == "t20i" for d in docs)  # format filter applied


@pytest.mark.parametrize("name,params", [("sparse", {}), ("weighted", {"alpha": 0.0})])
def test_keyword_strategies_find_exact_terms(index, name, params):
    client, emb, sparse = index
    r = get_retriever(name, client=client, collection="t", embedder=emb, sparse=sparse, **params)
    assert "Underarm" in r.invoke("underarm bowling", k=1)[0].page_content


def test_vectors_returned_only_when_asked(index):
    client, emb, sparse = index
    with_v = get_retriever(
        "dense", client=client, collection="t", embedder=emb, with_vectors=True
    ).invoke("x", k=1)
    without = get_retriever("dense", client=client, collection="t", embedder=emb).invoke("x", k=1)
    assert len(with_v[0].metadata["_dense"]) == 16
    assert "_dense" not in without[0].metadata


def test_hybrid_returns_vectors_for_mmr(index):
    client, emb, sparse = index
    docs = get_retriever(
        "hybrid",
        client=client,
        collection="t",
        embedder=emb,
        sparse=sparse,
        sparse_vector="splade",
        with_vectors=True,
    ).invoke("bowling", k=2)
    assert all(len(d.metadata["_dense"]) == 16 for d in docs)


def test_index_is_reused_when_config_unchanged():
    client, emb = get_client(":memory:"), DeterministicFakeEmbedding(size=8)
    first = ensure_index(client, "c", DOCS, emb, {})
    second = ensure_index(client, "c", DOCS, emb, {})
    assert not first.reused and second.reused and second.points == 3


def test_collection_name_changes_with_any_setting():
    a = collection_name({"name": "clause"}, {"model": "BAAI/bge-small-en-v1.5"}, ["bm25"])
    b = collection_name({"name": "clause"}, {"model": "BAAI/bge-small-en-v1.5"}, [])
    c = collection_name(
        {"name": "clause", "max_chars": 900}, {"model": "BAAI/bge-small-en-v1.5"}, ["bm25"]
    )
    assert len({a, b, c}) == 3 and a.startswith("clause__bge-small-en-v15__")
