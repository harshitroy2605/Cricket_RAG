# Phase 4: Embedding, retrieval and re-ranking experiments (progress tracker)

**Status:** 🟡 Built; awaiting user runs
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
- [ ] User machine: files in place, tests pass
- [ ] Run embedding experiment → record winner → set it in retrieval.yml and reranking.yml
- [ ] Run retrieval experiment → record winner → set it in reranking.yml
- [ ] Run re-ranking experiment → record winner
- [ ] Findings written in `docs/experiments/{embedding,retrieval,reranking}.md`

## Winners
| Component | Winner | Hit@5 | MRR@10 | Decided |
|---|---|---|---|---|
| Chunker | `clause` (1,500 chars) | 0.87 | 0.72 | 2026-11-15 |
| Embedder | – | | | |
| Retriever | – | | | |
| Re-ranker | – | | | |

## Decisions
| # | Decision | Reason |
|---|---|---|
| P4-1 | Experiments run in sequence; each fixes the previous winners | Greedy component search: affordable, and each result is attributable to one component (full grid = 8×9×7 = 504 runs) |
| P4-2 | One engine and YAML format for all components | Same evaluation code for every comparison, so results are comparable; new strategies need only a YAML line |
| P4-3 | Talk to Qdrant through `qdrant-client` directly, components wrapped as LangChain interfaces | Named dense + sparse vectors and server-side fusion are not exposed by the LangChain vector-store wrapper; LangChain stays the interface the agent uses |
| P4-4 | A difference counts only with McNemar p < 0.05; ties go to the cheaper option | 70 questions give wide intervals; avoids picking noise |
