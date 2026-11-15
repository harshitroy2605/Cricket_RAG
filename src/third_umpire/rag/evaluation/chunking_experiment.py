"""Run one chunking strategy end to end and measure it.

chunk all documents -> embed + index into its own Qdrant collection -> ask every
golden question (filtered by format) -> score the ranked results -> report.
Reused by scripts/run_chunking_experiment.py (with MLflow) and by the tests
(in-memory Qdrant, fake embeddings).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel

from third_umpire.rag.chunking import get_chunker
from third_umpire.rag.evaluation.golden import GoldenQuestion
from third_umpire.rag.evaluation.matching import is_relevant
from third_umpire.rag.evaluation.metrics import hit_at_k, ndcg_at_k, percentile, reciprocal_rank
from third_umpire.rag.indexing import build_collection, format_filter
from third_umpire.sources import RuleDocument


class ExperimentConfig(BaseModel):
    experiment: str
    embedding_model: str
    golden_set: Path
    k: int = 5
    search_k: int = 10
    relevance_threshold: float = 0.8
    strategies: dict[str, dict]


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass
class StrategyResult:
    strategy: str
    params: dict
    metrics: dict = field(default_factory=dict)
    per_question: list[dict] = field(default_factory=list)
    chunks: list = field(default_factory=list)


def _ranked_texts(hits, returns: str, limit: int) -> list[tuple[str, str]]:
    """(doc_id, text) in rank order; parent strategies return deduplicated parents."""
    out, seen = [], set()
    for h in hits:
        if returns == "parent":
            pid = h.metadata["parent_id"]
            if pid in seen:
                continue
            seen.add(pid)
            out.append((h.metadata["doc_id"], h.metadata["parent_text"]))
        else:
            out.append((h.metadata["doc_id"], h.page_content))
        if len(out) == limit:
            break
    return out


def run_strategy(
    name: str,
    params: dict,
    documents: list[RuleDocument],
    questions: list[GoldenQuestion],
    embedding: Embeddings,
    cfg: ExperimentConfig,
    location: str | None = None,
    token_counter=None,
    chunker_overrides: dict | None = None,
) -> StrategyResult:
    res = StrategyResult(name, params)
    chunker = get_chunker(name, **params, **(chunker_overrides or {}))

    t0 = time.perf_counter()
    for doc in documents:
        res.chunks.extend(chunker.chunk(doc))
    chunk_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    store = build_collection(
        res.chunks, f"chunk_{name}", embedding, mode="dense", location=location
    )
    index_s = time.perf_counter() - t0

    # parents need more raw hits, since several children can share one parent
    fetch = cfg.search_k * (4 if chunker.returns == "parent" else 1)
    latencies, context_chars = [], []
    for q in questions:
        t0 = time.perf_counter()
        hits = store.similarity_search(q.question, k=fetch, filter=format_filter(q.format))
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = _ranked_texts(hits, chunker.returns, cfg.search_k)
        rels = [
            is_relevant(d, t, q.doc_ids, q.evidence, cfg.relevance_threshold) for d, t in ranked
        ]
        context_chars.append(sum(len(t) for _, t in ranked[: cfg.k]))
        first = next((i for i, r in enumerate(rels, 1) if r), None)
        res.per_question.append(
            {
                "id": q.id,
                "kind": q.kind,
                "format": q.format,
                "question": q.question,
                "first_relevant_rank": first,
                f"hit@{cfg.k}": hit_at_k(rels, cfg.k),
                "rr": reciprocal_rank(rels, cfg.search_k),
                "top1_doc": ranked[0][0] if ranked else None,
            }
        )

    sizes = [len(c.page_content) for c in res.chunks]
    pq = res.per_question

    def mean_of(key, rows):
        return round(statistics.fmean(r[key] for r in rows), 4) if rows else 0.0

    rels_lists = [[r["first_relevant_rank"] == i for i in range(1, cfg.search_k + 1)] for r in pq]
    res.metrics = {
        "hit_at_1": round(statistics.fmean(hit_at_k(r, 1) for r in rels_lists), 4),
        f"hit_at_{cfg.k}": mean_of(f"hit@{cfg.k}", pq),
        f"mrr_at_{cfg.search_k}": mean_of("rr", pq),
        f"ndcg_at_{cfg.k}": round(statistics.fmean(ndcg_at_k(r, cfg.k) for r in rels_lists), 4),
        f"hit_at_{cfg.k}_general": mean_of(
            f"hit@{cfg.k}", [r for r in pq if r["kind"] == "general"]
        ),
        f"hit_at_{cfg.k}_format_specific": mean_of(
            f"hit@{cfg.k}", [r for r in pq if r["kind"] == "format_specific"]
        ),
        "n_chunks": len(res.chunks),
        "chunk_chars_median": statistics.median(sizes),
        "chunk_chars_max": max(sizes),
        "context_chars_at_k_mean": round(statistics.fmean(context_chars)),
        "chunking_seconds": round(chunk_s, 2),
        "indexing_seconds": round(index_s, 2),
        "query_ms_p50": round(percentile(latencies, 50), 1),
        "query_ms_p95": round(percentile(latencies, 95), 1),
    }
    if token_counter is not None:
        tokens = [token_counter(c.page_content) for c in res.chunks]
        res.metrics |= {
            "chunk_tokens_median": statistics.median(tokens),
            "chunk_tokens_max": max(tokens),
            "chunks_over_512_tokens": sum(t > 512 for t in tokens),
        }
    return res
