# Experiment 3: retrieval strategies

**Question:** does keyword search, or a combination of keyword and semantic search, find
rules better than semantic search alone, and which way of combining them works best?

## Controlled setup

Only the retriever changes.

| Held constant | Value |
|---|---|
| Chunking | `clause`, max 1,500 chars |
| Embedding | winner of experiment 2 (set in the YAML) |
| Re-ranking | None |
| Index | ONE Qdrant collection per chunker+embedder holding named vectors: `dense`, `bm25` (IDF modifier), `splade`; every variant queries the same index |
| Relevance | Chunk is from an accepted document and contains >= 80% of the verbatim evidence phrase |
| Questions | `eval/golden/rules_v1.jsonl`: 70 questions (40 general, 30 format-specific), filtered by format |
| Statistics | 95% Wilson interval on Hit@5; exact McNemar test (paired, same questions) against the baseline |

Config: [`experiments/retrieval.yml`](../../experiments/retrieval.yml) ·
component: [`rag/retrieval/`](../../src/third_umpire/rag/retrieval/) (each strategy is a LangChain `BaseRetriever`)

## Candidates

| Variant | How it ranks | Strength | Weakness |
|---|---|---|---|
| `dense` (baseline) | Embedding cosine similarity | Paraphrases ("ball hits the pad" ≈ LBW) | Exact terms and numbers ("21.18", "four overs") |
| `bm25` | Shared terms weighted by rarity (IDF applied by Qdrant) | Exact rule terms, clause numbers | Fails on paraphrase |
| `splade` | Learned sparse: a model predicts weighted terms, including related words | Keyword precision plus some synonyms | Larger index; slower encoding |
| `hybrid_rrf` | Dense + BM25, fused in Qdrant by reciprocal rank (1/(60+rank)) | Uses ranks only, so score scales never need aligning; the common default | Ignores how confident each list is |
| `hybrid_dbsf` | Dense + BM25, fused in Qdrant by distribution-based score fusion | Uses score magnitudes (normalised by mean/spread) | Sensitive to score outliers |
| `hybrid_rrf_splade` | Dense + SPLADE, RRF | Tests whether a better sparse side improves fusion | Cost of SPLADE |
| `weighted_a03/05/07` | Own implementation: min-max normalise each list, `alpha*dense + (1-alpha)*sparse` | A tunable knob, as exposed by Weaviate and others | `alpha` must be tuned per corpus |

All dense and sparse searches apply the same format filter (for example only T20I documents
for a T20I question) inside Qdrant, before ranking.

## What decides the winner

MRR@10 and Hit@5 (McNemar p < 0.05 to count as better), then retrieval latency.

## Results

Generated: [results/retrieval-strategies.md](results/retrieval-strategies.md) · MLflow experiment `retrieval-strategies`.

## Findings

Run on the user's laptop, 18 November 2026, with arctic-embed-m (winner of experiment 2).
A first run on the same day accidentally used bge-small (config not yet updated); it is kept
as a cross-check (`eval/results/retrieval-strategies_bge-small*.csv`).

| Variant | Hit@1 | Hit@5 | Hit@10 | MRR@10 | perm p (MRR) | Hit@1 win/loss | Retrieve p50 |
|---|---|---|---|---|---|---|---|
| hybrid_rrf_splade | 0.757 | **0.943** | **1.000** | **0.848** | 0.25 | 2 / 2 | 56.1 ms |
| **dense (baseline)** | **0.757** | 0.900 | 0.971 | 0.826 | – | – | 31.7 ms |
| weighted_a07 | 0.714 | 0.943 | 0.986 | 0.806 | 0.23 | 0 / 3 | 40.4 ms |
| splade | 0.700 | 0.929 | 0.957 | 0.783 | 0.32 | 7 / 11 | 32.6 ms |
| hybrid_rrf (bm25) | 0.629 | 0.929 | 0.986 | 0.771 | 0.043 (worse) | 1 / 10 | 31.5 ms |
| hybrid_dbsf (bm25) | 0.643 | 0.900 | 0.957 | 0.753 | 0.016 (worse) | 1 / 9 | 30.9 ms |
| weighted_a05 | 0.629 | 0.929 | 0.986 | 0.748 | 0.010 (worse) | 1 / 10 | 41.3 ms |
| weighted_a03 | 0.600 | 0.886 | 0.914 | 0.717 | 0.004 (worse) | 1 / 12 | 41.7 ms |
| bm25 | 0.471 | 0.857 | 0.857 | 0.620 | 0.0004 (worse) | 3 / 23 | 7.2 ms |

- **Winner by the pre-set rule: `dense`.** No strategy beats it on MRR with p < 0.05.
  Dense + SPLADE (RRF) has the best scores (MRR 0.848, Hit@5 0.943) but p = 0.25.
- **Mixing BM25 into Arctic hurts the top result** *(withdrawn after independent validation: on 200 questions written by ChatGPT and Gemini, BM25 fusions were slightly better than dense; pooled over 270 questions `hybrid_rrf` equals dense, p 0.90. See [independent-validation.md](independent-validation.md)).* Every BM25-based fusion except
  alpha 0.7 is significantly worse than dense on MRR; each loses 9–12 rank-1 answers and
  gains 1. Why BM25 displaces the right clause was not analysed.
- **SPLADE is the better keyword partner.** Dense + SPLADE beats dense + BM25 (same RRF
  fusion) with MRR p = 0.005.
- **The sparse side recovers the two answers dense never finds.** "When is a six awarded?":
  SPLADE ranks it 1st (BM25 and dense miss it; the chunk says "boundary 6"). "How many
  overs is the powerplay in a T20I?": BM25 ranks it 1st, dense misses. Dense + SPLADE has
  every answer in its top 10 (70/70); dense has 68/70.
- **Hybrid matters more for a weaker embedder.** With bge-small, dense + SPLADE beat dense
  significantly (MRR 0.803 vs 0.718, p = 0.003); with Arctic the gain shrinks to 0.022
  (p = 0.25). Arctic + dense alone (0.826) beats bge-small + the best hybrid (0.803).
- **Still unsolved:** the five-day Test question retrieves the four-day rule first in
  every strategy except SPLADE alone (metadata, not retrieval).

**Decision:** `dense` is the experiment-3 winner. Because re-ranking can only promote
answers that are among its candidates, experiment 4 runs every re-ranker on both dense and
dense + SPLADE candidates (decision P4-7).

**Independent validation (30 Nov 2026):** decision holds. Pooled over 270 questions, nothing beats dense significantly; weighted alpha 0.7 is the strongest challenger (0.758 vs 0.740, p 0.13). See [independent-validation.md](independent-validation.md).
