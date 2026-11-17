"""The experiment engine end to end: config -> pipeline -> metrics, fully offline."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.chunking import CHUNKERS
from third_umpire.rag.evaluation.experiment import (
    ExperimentConfig,
    Factories,
    compare_to_baseline,
    load_config,
    run_variant,
    sparse_needed,
)
from third_umpire.rag.evaluation.golden import GoldenQuestion
from third_umpire.rag.indexing import get_client
from third_umpire.rag.reranking import RERANKERS
from third_umpire.rag.retrieval import RETRIEVERS

QUESTIONS = [
    GoldenQuestion(
        id="q1",
        question="Is underarm bowling allowed?",
        format="t20i",
        doc_ids=["icc_men_t20i_pc_2026_10"],
        section_id="21.1",
        evidence="Underarm bowling shall not be permitted",
        kind="general",
    ),
    GoldenQuestion(
        id="q2",
        question="How many players in a team?",
        format="t20i",
        doc_ids=["icc_men_t20i_pc_2026_10"],
        section_id="1.1",
        evidence="each of 11 players, one of whom shall be captain",
        kind="general",
    ),
]


@pytest.mark.parametrize("path", sorted((PROJECT_ROOT / "experiments").glob("*.yml")))
def test_every_experiment_config_is_valid(path):
    cfg = load_config(path)
    for name in cfg.variants:
        p = cfg.pipeline(name)
        assert p.chunker["name"] in CHUNKERS
        assert p.retriever["name"] in RETRIEVERS
        assert p.reranker["name"] in RERANKERS
        assert "model" in p.embedder


def test_chunking_config_covers_every_chunker():
    cfg = load_config(PROJECT_ROOT / "experiments" / "chunking.yml")
    assert {cfg.pipeline(n).chunker["name"] for n in cfg.variants} == set(CHUNKERS)


def test_baseline_must_be_a_variant():
    with pytest.raises(ValueError, match="baseline"):
        ExperimentConfig(
            experiment="x",
            component="chunker",
            golden_set="g",
            base={},
            baseline="missing",
            variants={"a": {}},
        )


def test_reranking_reuses_the_retrieval_index():
    rr = sparse_needed(load_config(PROJECT_ROOT / "experiments" / "reranking.yml"))
    ret = sparse_needed(load_config(PROJECT_ROOT / "experiments" / "retrieval.yml"))
    assert list(rr.values()) == list(ret.values()) == [{"bm25", "splade"}]


def test_declared_index_must_cover_the_variants():
    cfg = config({"v": {"retriever": {"name": "sparse", "vector": "splade"}}})
    cfg.index_sparse = ["bm25"]
    with pytest.raises(ValueError, match="splade"):
        sparse_needed(cfg)


def test_one_index_carries_every_sparse_vector_the_variants_need():
    cfg = load_config(PROJECT_ROOT / "experiments" / "retrieval.yml")
    assert list(sparse_needed(cfg).values()) == [{"bm25", "splade"}]


def config(variants, base_extra=None):
    base = {"chunker": {"name": "clause"}, "embedder": {"model": "fake"}, **(base_extra or {})}
    return ExperimentConfig(
        experiment="t",
        component="retriever",
        golden_set="g",
        base=base,
        baseline=next(iter(variants)),
        variants=variants,
    )


@pytest.fixture
def fakes(fake_sparse):
    return Factories(embedder=lambda spec: DeterministicFakeEmbedding(size=16), sparse=fake_sparse)


@pytest.mark.parametrize(
    "variant",
    [
        {"retriever": {"name": "dense"}},
        {"retriever": {"name": "hybrid", "fusion": "rrf"}},
        {"retriever": {"name": "weighted", "alpha": 0.5}},
        {"reranker": {"name": "mmr"}},
    ],
)
def test_run_variant_end_to_end(variant, t20i_doc, synthetic_source, fakes):
    cfg = config({"v": variant})
    res = run_variant("v", cfg, [t20i_doc], QUESTIONS, get_client(":memory:"), fakes)
    assert len(res.per_question) == 2
    assert res.metrics["hit_at_5"] == 1.0  # tiny corpus: the answer must be in the top 5
    for key in ("mrr_at_10", "hit_at_5_ci_low", "retrieve_ms_p50", "rerank_ms_p50"):
        assert key in res.metrics


def test_cross_encoder_variant_and_parent_child(
    t20i_doc, synthetic_source, offline, fakes, fake_cross_encoder
):
    cfg = config(
        {"ce": {"chunker": {"name": "parent_child"}, "reranker": {"name": "cross_encoder"}}},
        {"candidates": 20},
    )
    f = Factories(
        embedder=fakes.embedder,
        sparse=fakes.sparse,
        chunker_kwargs=offline["parent_child"],
        reranker_kwargs={"scorer": fake_cross_encoder},
    )
    res = run_variant("ce", cfg, [t20i_doc], QUESTIONS, get_client(":memory:"), f)
    assert res.metrics["hit_at_1"] == 1.0  # word-overlap scorer puts the answer first


def test_baseline_comparison_adds_paired_stats(t20i_doc, synthetic_source, fakes):
    cfg = config(
        {"dense": {"retriever": {"name": "dense"}}, "bm25": {"retriever": {"name": "sparse"}}}
    )
    client = get_client(":memory:")
    results = [
        run_variant(n, cfg, [t20i_doc], QUESTIONS, client, fakes, sparse_for_index={"bm25"})
        for n in cfg.variants
    ]
    compare_to_baseline(results, cfg)
    assert results[0].metrics["mcnemar_p"] == 1.0  # baseline vs itself
    assert results[0].metrics["perm_p_mrr"] == 1.0
    assert "mcnemar_p_hit1" in results[1].metrics
    assert results[1].metrics["index_reused"] == 1  # same chunker+embedder -> same index
