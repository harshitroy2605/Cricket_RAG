# Experiment 4: re-ranking

**Question:** does re-scoring the retriever's top 20 candidates put the right rule higher,
and is the extra latency worth it?

## Controlled setup

Only the re-ranker changes. The retriever returns 20 candidates; the re-ranker reorders
them; the top 10 are scored (top 5 = what the LLM would receive).

| Held constant | Value |
|---|---|
| Chunking | `clause`, max 1,500 chars |
| Embedding, retrieval | winners of experiments 2 and 3 (set in the YAML) |
| Candidates | 20 |
| Relevance | Chunk is from an accepted document and contains >= 80% of the verbatim evidence phrase |
| Questions | `eval/golden/rules_v1.jsonl`: 70 questions (40 general, 30 format-specific), filtered by format |
| Statistics | 95% Wilson interval on Hit@5; exact McNemar test (paired, same questions) against the baseline |

Config: [`experiments/reranking.yml`](../../experiments/reranking.yml) ·
component: [`rag/reranking/`](../../src/third_umpire/rag/reranking/) (each strategy is a LangChain `BaseDocumentCompressor`)

## Candidates

| Variant | Method | Size | Notes |
|---|---|---|---|
| `none` (baseline) | Keep the retriever's order | – | |
| `mmr_07`, `mmr_05` | Own implementation of maximal marginal relevance: relevance minus similarity to already-picked results | – | Targets near-duplicates (Test and four-day Test share most clauses); may demote a second relevant chunk |
| `minilm_l6_ce` | Cross-encoder Xenova/ms-marco-MiniLM-L-6-v2 | 0.08 GB | Fast, widely used |
| `minilm_l12_ce` | Cross-encoder ms-marco-MiniLM-L-12-v2 | 0.12 GB | Deeper version of the same |
| `jina_turbo_ce` | Cross-encoder jinaai/jina-reranker-v1-turbo-en | 0.15 GB | Distilled for speed, 8k context |
| `bge_reranker_ce` | Cross-encoder BAAI/bge-reranker-base | 1.0 GB | Strongest here; slowest on CPU |

**Why two stages.** The embedding model encodes question and chunk separately (a
bi-encoder): fast enough to search every chunk, but the two texts never interact. A
cross-encoder reads question and chunk together and outputs one relevance score: more
accurate, but too slow for the whole corpus. So: retrieve 20 cheaply, re-score only those.

## What decides the winner

MRR@10 and Hit@1 (re-ranking mostly moves answers to the top), McNemar p < 0.05,
then `rerank_ms_p95`: anything over about 500 ms per question on CPU hurts a chat UI.

## Results

Generated: [results/reranking-strategies.md](results/reranking-strategies.md) · MLflow experiment `reranking-strategies`.

## Findings

_Pending the run on the user's laptop._
