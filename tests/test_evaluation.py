"""Metrics, relevance matching, the golden set, and one full experiment run offline."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.chunking_experiment import (
    ExperimentConfig,
    load_config,
    run_strategy,
)
from third_umpire.rag.evaluation.golden import GoldenQuestion, load_golden
from third_umpire.rag.evaluation.matching import evidence_coverage, is_relevant
from third_umpire.rag.evaluation.metrics import hit_at_k, ndcg_at_k, reciprocal_rank


def test_metrics():
    rels = [False, True, False]
    assert hit_at_k(rels, 1) == 0 and hit_at_k(rels, 2) == 1
    assert reciprocal_rank(rels, 10) == 0.5
    assert ndcg_at_k([True], 5) == 1.0
    assert 0 < ndcg_at_k(rels, 5) < 1


def test_matching_ignores_formatting_and_tolerates_cut_phrases():
    ev = "Underarm bowling shall not be permitted"
    assert evidence_coverage(ev, "- 21.1.2 **Underarm   bowling\nshall not be permitted.**") == 1.0
    # a chunk boundary that clips a few characters still counts (>= 80% of the phrase)...
    assert evidence_coverage(ev, "...underarm bowling shall not be permit") >= 0.8
    # ...but losing the key word does not: without "permitted" the answer is missing
    assert evidence_coverage(ev, "...underarm bowling shall not be") < 0.8
    assert not is_relevant("other_doc", ev, ["icc_men_t20i_pc_2026_10"], ev)


def test_golden_set_is_valid_and_balanced():
    qs = load_golden(PROJECT_ROOT / "eval" / "golden" / "rules_v1.jsonl")
    assert len(qs) == 70 and len({q.id for q in qs}) == 70
    assert {q.format for q in qs} == {"test", "odi", "t20i"}
    assert sum(q.kind == "format_specific" for q in qs) == 30


def test_experiment_config_names_only_registered_strategies():
    from third_umpire.rag.chunking import CHUNKERS

    cfg = load_config(PROJECT_ROOT / "experiments" / "chunking.yml")
    assert set(cfg.strategies) == set(CHUNKERS)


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


@pytest.mark.parametrize("name", ["clause", "parent_child"])
def test_run_strategy_end_to_end(name, t20i_doc, synthetic_source, offline):
    cfg = ExperimentConfig(
        experiment="t",
        embedding_model="fake",
        golden_set="x",
        k=5,
        search_k=10,
        strategies={name: {}},
    )
    res = run_strategy(
        name,
        {},
        [t20i_doc],
        QUESTIONS,
        DeterministicFakeEmbedding(size=16),
        cfg,
        location=":memory:",
        chunker_overrides=offline[name],
    )
    assert len(res.per_question) == 2
    # tiny corpus + k=5 -> the relevant chunk must be among the results
    assert res.metrics["hit_at_5"] == 1.0
    for key in ("mrr_at_10", "n_chunks", "indexing_seconds", "query_ms_p95"):
        assert key in res.metrics
