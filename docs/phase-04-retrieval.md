# Phase 4: Embedding, retrieval and re-ranking experiments (progress tracker)

**Status:** ✅ Complete
**Goal:** Pick each remaining RAG component by measurement: embedding model → retrieval strategy → re-ranker, each experiment fixing the previous winners.

## Checklist
- [x] Generic experiment engine: one YAML format (`base` + `variants` + `baseline`) and one runner for every component
- [x] Index cache: one Qdrant collection per chunker+embedder config (fingerprint), reused across variants
- [x] MLflow run now wraps the work (real durations); pipeline logged as params
- [x] Statistics: 95% Wilson interval on Hit@5; exact McNemar test vs baseline
- [x] Embedding component: explicit model prefixes (presets), length-sorted batches; 8 variants
- [x] Sparse encoders: BM25 (Qdrant IDF modifier), SPLADE
- [x] Indexing rewritten on `qdrant-client`: named vectors `dense` + `bm25` + `splade`
- [x] Retrieval component (LangChain `BaseRetriever`): dense, sparse, hybrid RRF/DBSF (in Qdrant), weighted fusion (own); 9 variants
- [x] Re-ranking component (LangChain `BaseDocumentCompressor`): none, MMR (own), 4 cross-encoders; 7 variants
- [x] Chunking experiment ported to the new engine; chunking findings written
- [x] 60 tests offline; dry run of every config on the real PDFs + 70 questions (fake models)
- [x] User machine: files in place, tests pass
- [x] Run embedding experiment (2026-11-16, all 8 models)
- [x] Re-run with MRR/hit@1 tests (indexes reused) → winner arctic_m → set in retrieval.yml and reranking.yml
- [x] Embedding report: per-question analysis, model profiling (memory, speed, real token limits)
- [x] Retrieval experiment (2026-11-18; first attempt OOM in SPLADE → batch fix; second used bge-small by mistake, kept as cross-check; third with arctic) → winner dense
- [x] reranking.yml: re-rankers on two candidate sources (dense, dense+SPLADE), reuses the retrieval index
- [x] Run re-ranking experiment (2026-11-18, 14 variants) → winner: no re-ranking
- [x] Findings written in `docs/experiments/{embedding,retrieval,reranking}.md`
- [x] Independent validation: 100 ChatGPT + 100 Gemini questions, all four experiments re-run, pooled analysis (`independent-validation.md`)

## Winners
| Component | Winner | Hit@5 | MRR@10 | Decided |
|---|---|---|---|---|
| Chunker | `clause` (1,500 chars) | 0.87 | 0.72 | 2026-11-15 |
| Embedder | `snowflake-arctic-embed-m` | 0.90 | 0.83 (perm p 0.006 vs bge-small) | 2026-11-16 |
| Retriever | `dense` (no fusion significantly better; dense+SPLADE best MRR 0.848, p 0.25) | 0.90 | 0.83 | 2026-11-18 |
| Re-ranker | none (no re-ranker beat dense significantly; cross-encoders cost 1.1–7.2 s/question on CPU) | 0.90 | 0.83 | 2026-11-18 |

## Decisions
| # | Decision | Reason |
|---|---|---|
| P4-1 | Experiments run in sequence; each fixes the previous winners | Greedy component search: affordable, and each result is attributable to one component (full grid = 8×9×7 = 504 runs) |
| P4-2 | One engine and YAML format for all components | Same evaluation code for every comparison, so results are comparable; new strategies need only a YAML line |
| P4-3 | Talk to Qdrant through `qdrant-client` directly, components wrapped as LangChain interfaces | Named dense + sparse vectors and server-side fusion are not exposed by the LangChain vector-store wrapper; LangChain stays the interface the agent uses |
| P4-4 | A difference counts only with p < 0.05 in a paired test; otherwise the cheaper option wins | 70 questions give wide intervals; avoids picking noise |
| P4-10 | (2026-11-30) All four decisions confirmed on 200 independent questions (ChatGPT, Gemini) and 270 pooled; carry weighted alpha 0.7 and MiniLM re-ranking into Phase 6 as challengers | Removes the author-bias threat; two findings withdrawn (BM25 fusion hurts; biggest re-ranker worst) |
| P4-9 | Final retrieval pipeline: clause → arctic-embed-m → dense, no re-ranking. Revisit MiniLM-L12 re-ranking and dense+SPLADE candidates with a larger golden set | Pre-set rule (P4-4): nothing beat it at p < 0.05; it is also the cheapest and fastest (29 ms) |
| P4-7 | Re-rankers are tested on two candidate sources: dense (exp-3 winner) and dense+SPLADE RRF | A re-ranker can only promote what it receives; dense+SPLADE has 70/70 answers in its top 10 vs 68/70. Fixed before experiment 4 ran |
| P4-8 | SPLADE encodes in batches of 8 | FastEmbed's default batch of 256 needed 12.4 GB (vocab 30,522 × tokens × batch × 4 bytes) and crashed |
| P4-6 | Every report claim must come from a measurement; deployment cost measured by a profiler (fresh process per model) | A hosting claim made without measurement was withdrawn; token counts were found capped and re-measured |
| P4-5 | (2026-11-16, after the first embedding run) Primary test = paired permutation test on reciprocal rank (MRR); McNemar on hit@1 and hit@5 reported alongside | Hit@5 is saturated (0.86–0.91 for the top six models), so a hit@5-only test cannot see ranking gains such as arctic's hit@1 0.76 vs 0.61. Rule fixed before the new p-values were computed |
