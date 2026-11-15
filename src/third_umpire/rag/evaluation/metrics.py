"""Standard information-retrieval metrics over a ranked list of relevance flags.

`rels` is the ranked result list for one question, True where the result is relevant.
- hit@k: 1 if any of the top k is relevant (a.k.a. recall@k with one target)
- reciprocal rank: 1/rank of the first relevant result (MRR = mean over questions)
- nDCG@k: rewards relevant results near the top; binary gains, ideal = relevant at rank 1
"""

from __future__ import annotations

import math


def hit_at_k(rels: list[bool], k: int) -> float:
    return float(any(rels[:k]))


def reciprocal_rank(rels: list[bool], k: int) -> float:
    for i, r in enumerate(rels[:k], start=1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rels: list[bool], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(rels[:k], start=1) if r)
    n_rel = min(sum(rels), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel + 1))
    return dcg / idcg if idcg else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]
