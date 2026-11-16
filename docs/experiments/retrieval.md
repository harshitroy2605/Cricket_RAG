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

_Pending the run on the user's laptop._
