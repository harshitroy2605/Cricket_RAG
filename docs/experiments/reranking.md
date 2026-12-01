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

Run on the user's laptop, 18 November 2026: arctic-embed-m, 20 candidates per question,
14 variants (7 re-rankers × 2 candidate sources, decision P4-7). Re-rank times are per
question, on CPU, for 20 candidates.

| Variant | Hit@1 | Hit@5 | MRR@10 | perm p (MRR) | Hit@5 win/loss (p) | Retrieve p50 | Re-rank p50 / p95 |
|---|---|---|---|---|---|---|---|
| minilm_l6_ce_hybrid | 0.786 | 0.957 | **0.855** | 0.46 | 6 / 2 (0.29) | 90 ms | 1.1 s / 1.5 s |
| none_hybrid | 0.771 | 0.943 | 0.855 | 0.15 | 4 / 1 (0.38) | 60 ms | – |
| minilm_l12_ce_hybrid | 0.771 | **0.971** | 0.851 | 0.52 | 6 / 1 (0.13) | 85 ms | 2.2 s / 2.9 s |
| minilm_l6_ce_dense | 0.786 | 0.943 | 0.848 | 0.58 | 5 / 2 (0.45) | 34 ms | 1.1 s / 1.5 s |
| minilm_l12_ce_dense | 0.757 | **0.971** | 0.837 | 0.76 | 5 / 0 (0.06) | 35 ms | 2.2 s / 3.0 s |
| mmr_07_hybrid | 0.757 | 0.929 | 0.828 | 0.82 | 4 / 2 | 62 ms | 26 ms |
| **none_dense (baseline)** | 0.757 | 0.900 | 0.826 | – | – | 29 ms | – |
| mmr_07_dense | 0.757 | 0.914 | 0.820 | 0.56 | 3 / 2 | 33 ms | 23 ms |
| mmr_05_hybrid | 0.757 | 0.871 | 0.807 | 0.27 | 4 / 6 | 64 ms | 26 ms |
| jina_turbo_ce_hybrid | 0.729 | 0.957 | 0.807 | 0.67 | 5 / 1 | 82 ms | 1.5 s / 1.7 s |
| jina_turbo_ce_dense | 0.729 | 0.957 | 0.804 | 0.63 | 5 / 1 | 33 ms | 1.5 s / 1.6 s |
| mmr_05_dense | 0.757 | 0.857 | 0.793 | 0.032 (worse) | 3 / 6 | 31 ms | 23 ms |
| bge_reranker_ce_hybrid | 0.657 | 0.943 | 0.782 | 0.32 | 6 / 3 | 88 ms | 7.2 s / 8.5 s |
| bge_reranker_ce_dense | 0.643 | 0.957 | 0.770 | 0.17 | 5 / 1 | 35 ms | 6.0 s / 7.3 s |

- **Winner by the pre-set rule: `none_dense`** (dense retrieval, no re-ranking). No
  combination beats it on MRR with p < 0.05; the best MRR (0.855) has p = 0.46.
- **Cross-encoders mostly move answers INTO the top 5, not to rank 1.** MiniLM-L12 on dense
  candidates: Hit@5 0.971 vs 0.900, 5 gains and 0 losses (p = 0.0625, not significant),
  but MRR unchanged (p = 0.76) because it also swaps rank-1 answers (7 gained, 7 lost).
- **The strongest model on paper ranked worst here** *(not replicated on independent questions: mid-table there; pooled not significantly different from MiniLM-L6, p 0.12)*. bge-reranker-base (1.0 GB) loses 14
  rank-1 answers and gains 6 vs the baseline, and is significantly worse than MiniLM-L6
  at Hit@1 (3 / 13, p = 0.021). 9 of its 14 losses are format-specific questions. Why was
  not analysed.
- **The cost is large on CPU:** 1.1 s (MiniLM-L6) to 7.2 s (bge-reranker) per question,
  against 29 ms for the whole dense retrieval.
- **MMR does not help.** It changes no rank-1 answer and lambda 0.5 is significantly
  worse (p = 0.032): pushing down near-duplicates also pushed down relevant chunks.
- **Hybrid candidates fix the two vocabulary misses** ("six", "powerplay"; 70/70 answers in
  the top 10 vs 68/70), but its overall gain over dense is not significant (p = 0.15).
- **Observed instability:** `none_hybrid` (fused list cut at 20) and experiment 3's
  `hybrid_rrf_splade` (cut at 10) differ on 3 questions, each a swap between ranks 1 and 2.
  Tied fusion scores are the likely cause; not verified. Dense results were identical.

**Decision:** no re-ranker. The retrieval pipeline is clause chunking → arctic-embed-m →
dense retrieval (Hit@5 0.90, MRR 0.826, 29 ms). Two options are recorded for when more
evaluation data exists: MiniLM-L12 re-ranking (Hit@5 0.971, +2.2 s) and dense + SPLADE
candidates (fixes vocabulary misses, +30 ms).

**Independent validation (30 Nov 2026):** decision holds, narrowly. Pooled over 270 questions MiniLM-L12 re-ranking reaches MRR 0.777 vs 0.740 (p 0.051) and MiniLM-L6 p 0.055; MMR is significantly worse (p <= 0.002). See [independent-validation.md](independent-validation.md).
