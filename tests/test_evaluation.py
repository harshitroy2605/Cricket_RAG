"""Relevance matching, metrics, statistics and the golden set."""

import pytest

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.golden import load_golden
from third_umpire.rag.evaluation.matching import evidence_coverage, is_relevant
from third_umpire.rag.evaluation.metrics import hit_at_k, ndcg_at_k, reciprocal_rank
from third_umpire.rag.evaluation.stats import (
    mcnemar_exact,
    paired_permutation_test,
    wilson_interval,
)


def test_metrics():
    rels = [False, True, False]
    assert hit_at_k(rels, 1) == 0.0
    assert hit_at_k(rels, 2) == 1.0
    assert reciprocal_rank(rels, 10) == 0.5
    assert 0 < ndcg_at_k(rels, 5) < 1
    assert ndcg_at_k([True], 5) == 1.0


def test_matching_ignores_formatting_and_tolerates_cut_phrases():
    ev = "Underarm bowling shall not be permitted"
    assert evidence_coverage(ev, "- **Underarm   bowling** shall not be permitted.") == 1.0
    assert evidence_coverage(ev, "...rarm bowling shall not be permitted") >= 0.8
    assert evidence_coverage(ev, "Overarm only") < 0.5
    assert not is_relevant("other_doc", ev, ["t20i"], ev)


def test_golden_set_is_valid_and_balanced():
    qs = load_golden(PROJECT_ROOT / "eval" / "golden" / "rules_v1.jsonl")
    assert len(qs) == 70
    assert len({q.id for q in qs}) == 70
    assert {q.kind for q in qs} == {"general", "format_specific"}


def test_wilson_interval_matches_known_values():
    lo, hi = wilson_interval(56, 70)  # hit rate 0.80 on 70 questions
    assert round(lo, 2) == 0.69 and round(hi, 2) == 0.88
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_mcnemar_counts_only_disagreements():
    a = [True] * 10 + [False] * 2
    b = [True] * 2 + [False] * 10
    only_a, only_b, p = mcnemar_exact(a, b)
    assert (only_a, only_b) == (8, 0)
    assert p < 0.01  # 8-0 split is very unlikely by chance
    assert mcnemar_exact(a, a)[2] == 1.0  # identical results: no evidence of difference


def test_permutation_test_separates_real_gaps_from_noise():
    better = [1.0] * 20 + [0.5] * 10
    worse = [0.5] * 20 + [0.5] * 10
    assert paired_permutation_test(better, worse) < 0.01
    noisy_a = [1.0, 0.0] * 15
    noisy_b = [0.0, 1.0] * 15
    assert paired_permutation_test(noisy_a, noisy_b) == 1.0  # equal means


def test_several_question_files_load_together_with_unique_ids(tmp_path):
    from third_umpire.rag.evaluation.golden import load_golden_sets

    line = (
        '{"id": "%s", "question": "q?", "format": "t20i", "doc_ids": ["d"], '
        '"section_id": "1", "evidence": "e", "kind": "general"}\n'
    )
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(line % "x1")
    b.write_text(line % "y1")
    assert [q.id for q in load_golden_sets([a, b])] == ["x1", "y1"]
    b.write_text(line % "x1")
    with pytest.raises(ValueError, match="duplicate"):
        load_golden_sets([a, b])
