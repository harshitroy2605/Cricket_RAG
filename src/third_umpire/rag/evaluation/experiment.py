"""One experiment engine for every RAG component.

A pipeline = chunker -> embedder -> (index) -> retriever -> re-ranker. An experiment
YAML fixes a `base` pipeline and lists `variants` that each replace ONE component
(the one under test); everything else is held constant, so differences in the scores
are caused by that component. The same code runs the chunking, embedding, retrieval
and re-ranking experiments, and the tests (in-memory Qdrant, fake models).

    base:     {chunker: {...}, embedder: {...}, retriever: {...}, reranker: {...}}
    variants: {name: {embedder: {...}}, ...}     # each replaces whole component blocks
    baseline: name                                # compared against with McNemar
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from langchain_core.documents import Document
from pydantic import BaseModel, model_validator

from third_umpire.rag.chunking import get_chunker
from third_umpire.rag.embedding import FastEmbedSparseEncoder, get_embedder
from third_umpire.rag.evaluation.golden import GoldenQuestion
from third_umpire.rag.evaluation.matching import is_relevant
from third_umpire.rag.evaluation.metrics import hit_at_k, ndcg_at_k, percentile, reciprocal_rank
from third_umpire.rag.evaluation.stats import (
    mcnemar_exact,
    paired_permutation_test,
    wilson_interval,
)
from third_umpire.rag.indexing import collection_name, ensure_index
from third_umpire.rag.reranking import RERANKERS, get_reranker
from third_umpire.rag.retrieval import RETRIEVERS, build_filter, detect_test_variant, get_retriever
from third_umpire.sources import RuleDocument

COMPONENTS = ("chunker", "embedder", "retriever", "reranker")


class Pipeline(BaseModel):
    chunker: dict
    embedder: dict
    retriever: dict = {"name": "dense"}
    reranker: dict = {"name": "none"}
    candidates: int = 10  # retrieved per question before re-ranking

    def params(self, component: str) -> dict:
        return {k: v for k, v in getattr(self, component).items() if k != "name"}


class ExperimentConfig(BaseModel):
    experiment: str
    component: Literal["chunker", "embedder", "retriever", "reranker"]
    golden_set: Path
    k: int = 5
    search_k: int = 10
    relevance_threshold: float = 0.8
    base: dict
    baseline: str
    variants: dict[str, dict]
    # Sparse vectors the index must hold. Leave unset to derive them from the variants;
    # set it to reuse an index built by an earlier experiment (same chunker + embedder +
    # sparse set = same collection, no re-embedding).
    index_sparse: list[str] | None = None
    # Narrow Test questions that name "five-day" or "four-day" to that rule book (P5-1).
    # Runs before 30 Nov 2026 used the format filter only; set false to reproduce them.
    variant_filter: bool = True

    @model_validator(mode="after")
    def _check(self):
        if self.baseline not in self.variants:
            raise ValueError(f"baseline '{self.baseline}' is not one of the variants")
        for name, v in self.variants.items():
            if unknown := set(v) - {*COMPONENTS, "candidates"}:
                raise ValueError(f"variant '{name}' has unknown keys {unknown}")
        return self

    def pipeline(self, variant: str) -> Pipeline:
        return Pipeline.model_validate({**self.base, **self.variants[variant]})


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass
class VariantResult:
    variant: str
    pipeline: Pipeline
    metrics: dict = field(default_factory=dict)
    per_question: list[dict] = field(default_factory=list)
    chunks: list[Document] = field(default_factory=list)
    collection: str = ""
    run_id: str = ""


@dataclass
class Factories:
    """How components are built; tests swap in fakes, real runs use the defaults."""

    embedder: Callable = lambda spec: get_embedder(
        spec["model"], **{k: v for k, v in spec.items() if k != "model"}
    )
    sparse: Callable = FastEmbedSparseEncoder
    chunker_kwargs: dict = field(default_factory=dict)  # e.g. a fake tokenizer in tests
    reranker_kwargs: dict = field(default_factory=dict)  # e.g. {"scorer": fake} in tests
    token_counter: Callable | None = None


def sparse_needed(cfg: ExperimentConfig) -> dict[str, set[str]]:
    """Sparse vectors each index must hold, so one index serves every variant using it."""
    need: dict[str, set[str]] = {}
    for name in cfg.variants:
        p = cfg.pipeline(name)
        key = repr((p.chunker, p.embedder))
        cls = RETRIEVERS[p.retriever["name"]]
        need.setdefault(key, set()).update(cls.required_sparse(p.params("retriever")))
    if cfg.index_sparse is not None:
        declared = set(cfg.index_sparse)
        for key, required in need.items():
            if missing := required - declared:
                raise ValueError(f"index_sparse lacks {sorted(missing)} needed by the variants")
            need[key] = declared
    return need


def _as_parents(docs: list[Document]) -> list[Document]:
    """Parent-child chunking: swap each hit for its parent, dropping repeats."""
    out, seen = [], set()
    for d in docs:
        pid = d.metadata["parent_id"]
        if pid not in seen:
            seen.add(pid)
            meta = {k: v for k, v in d.metadata.items() if k != "parent_text"}
            out.append(Document(page_content=d.metadata["parent_text"], metadata=meta))
    return out


def run_variant(
    name: str,
    cfg: ExperimentConfig,
    documents: list[RuleDocument],
    questions: list[GoldenQuestion],
    client,
    factories: Factories | None = None,
    sparse_for_index: set[str] | None = None,
) -> VariantResult:
    f = factories or Factories()
    p = cfg.pipeline(name)
    res = VariantResult(name, p)

    embedder = f.embedder(p.embedder)
    chunker = get_chunker(p.chunker["name"], **p.params("chunker"), **f.chunker_kwargs)
    t0 = time.perf_counter()
    for doc in documents:
        res.chunks.extend(chunker.chunk(doc))
    chunk_s = time.perf_counter() - t0

    retr_cls = RETRIEVERS[p.retriever["name"]]
    sparse_names = sorted(sparse_for_index or retr_cls.required_sparse(p.params("retriever")))
    encoders = {n: f.sparse(n) for n in sparse_names}
    res.collection = collection_name(p.chunker, p.embedder, sparse_names)
    stats = ensure_index(client, res.collection, res.chunks, embedder, encoders)

    rerank_cls = RERANKERS[p.reranker["name"]]
    parents = chunker.returns == "parent"
    fetch = max(p.candidates, cfg.search_k) * (4 if parents else 1)
    retriever = get_retriever(
        p.retriever["name"],
        client=client,
        collection=res.collection,
        embedder=embedder,
        sparse=encoders,
        k=fetch,
        with_vectors=rerank_cls.needs_vectors,
        **p.params("retriever"),
    )
    reranker = get_reranker(
        p.reranker["name"],
        top_n=cfg.search_k,
        embedder=embedder,
        **p.params("reranker"),
        **f.reranker_kwargs,
    )

    retrieve_ms, rerank_ms, context_chars = [], [], []
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.invoke(
            q.question,
            filter=build_filter(
                q.format, detect_test_variant(q.question) if cfg.variant_filter else None
            ),
            k=fetch,
        )
        if parents:
            hits = _as_parents(hits)
        hits = hits[: max(p.candidates, cfg.search_k)]
        t1 = time.perf_counter()
        ranked = reranker.compress_documents(hits, q.question)[: cfg.search_k]
        t2 = time.perf_counter()
        retrieve_ms.append((t1 - t0) * 1000)
        rerank_ms.append((t2 - t1) * 1000)

        rels = [
            is_relevant(
                d.metadata["doc_id"], d.page_content, q.doc_ids, q.evidence, cfg.relevance_threshold
            )
            for d in ranked
        ]
        context_chars.append(sum(len(d.page_content) for d in ranked[: cfg.k]))
        res.per_question.append(
            {
                "id": q.id,
                "kind": q.kind,
                "format": q.format,
                "question": q.question,
                "first_relevant_rank": next((i for i, r in enumerate(rels, 1) if r), None),
                "hit@1": hit_at_k(rels, 1),
                f"hit@{cfg.k}": hit_at_k(rels, cfg.k),
                "rr": reciprocal_rank(rels, cfg.search_k),
                f"ndcg@{cfg.k}": ndcg_at_k(rels, cfg.k),
                "top1_doc": ranked[0].metadata["doc_id"] if ranked else None,
            }
        )

    res.metrics = _summarise(res, cfg, f, chunk_s, stats, retrieve_ms, rerank_ms, context_chars)
    return res


def _summarise(res, cfg, f, chunk_s, stats, retrieve_ms, rerank_ms, context_chars) -> dict:
    pq, k = res.per_question, cfg.k

    def mean(key, rows=pq):
        return round(statistics.fmean(r[key] for r in rows), 4) if rows else 0.0

    hits = int(sum(r[f"hit@{k}"] for r in pq))
    lo, hi = wilson_interval(hits, len(pq))
    sizes = [len(c.page_content) for c in res.chunks]
    m = {
        "hit_at_1": mean("hit@1"),
        f"hit_at_{k}": mean(f"hit@{k}"),
        f"hit_at_{k}_ci_low": round(lo, 3),
        f"hit_at_{k}_ci_high": round(hi, 3),
        f"mrr_at_{cfg.search_k}": mean("rr"),
        f"ndcg_at_{k}": mean(f"ndcg@{k}"),
        f"hit_at_{k}_general": mean(f"hit@{k}", [r for r in pq if r["kind"] == "general"]),
        f"hit_at_{k}_format_specific": mean(
            f"hit@{k}", [r for r in pq if r["kind"] == "format_specific"]
        ),
        "n_chunks": len(res.chunks),
        "chunk_chars_median": statistics.median(sizes),
        "chunk_chars_max": max(sizes),
        "context_chars_at_k_mean": round(statistics.fmean(context_chars)),
        "chunking_seconds": round(chunk_s, 2),
        "indexing_seconds": stats.seconds,
        "index_reused": int(stats.reused),
        "retrieve_ms_p50": round(percentile(retrieve_ms, 50), 1),
        "retrieve_ms_p95": round(percentile(retrieve_ms, 95), 1),
        "rerank_ms_p50": round(percentile(rerank_ms, 50), 1),
        "rerank_ms_p95": round(percentile(rerank_ms, 95), 1),
    }
    if f.token_counter is not None:
        tokens = [f.token_counter(c.page_content) for c in res.chunks]
        m |= {
            "chunk_tokens_median": statistics.median(tokens),
            "chunk_tokens_max": max(tokens),
            "chunks_over_256_tokens": sum(t > 256 for t in tokens),
            "chunks_over_512_tokens": sum(t > 512 for t in tokens),
        }
    return m


def compare_to_baseline(results: list[VariantResult], cfg: ExperimentConfig) -> None:
    """Paired tests against the baseline on the same questions.

    - mcnemar_p      : hit@k (is the answer in what the LLM receives?)
    - mcnemar_p_hit1 : hit@1 (is the answer ranked first?)
    - perm_p_mrr     : reciprocal rank, paired permutation test (ranking quality overall)
    """
    base = next(r for r in results if r.variant == cfg.baseline)
    key = f"hit@{cfg.k}"
    for r in results:
        wins, losses, p = mcnemar_exact(
            [bool(x[key]) for x in r.per_question], [bool(x[key]) for x in base.per_question]
        )
        w1, l1, p1 = mcnemar_exact(
            [bool(x["hit@1"]) for x in r.per_question],
            [bool(x["hit@1"]) for x in base.per_question],
        )
        p_rr = paired_permutation_test(
            [x["rr"] for x in r.per_question], [x["rr"] for x in base.per_question]
        )
        r.metrics |= {
            "wins_vs_baseline": wins,
            "losses_vs_baseline": losses,
            "mcnemar_p": round(p, 4),
            "hit1_wins_vs_baseline": w1,
            "hit1_losses_vs_baseline": l1,
            "mcnemar_p_hit1": round(p1, 4),
            "perm_p_mrr": round(p_rr, 4),
        }
