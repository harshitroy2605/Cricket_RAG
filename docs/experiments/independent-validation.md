# Independent validation: re-running all four experiments on questions written by other AIs

**Why.** All three experiment reports listed the same threat to validity: one author wrote
the clause chunker *and* the 70 golden questions, which could favour clause chunks and
lexically close models. To test the decisions against that bias, two other AIs (ChatGPT and
Gemini) were each given the four ICC PDFs and a fixed prompt, without seeing our questions or
code, and asked for 100 questions each in the golden-set format, with verbatim evidence.

**How.**
- `scripts/validate_golden.py` checked every line against the PDFs (evidence must appear
  verbatim in every listed document; wrong-format or non-matching documents removed). Both
  sets kept 100 questions: ChatGPT 35 T20I / 30 ODI / 35 Test, 57 general / 43
  format-specific; Gemini 34 / 28 / 38, 55 / 45.
- Question wording reuses the evidence about as much as the original set (median word
  overlap: original 21%, ChatGPT 25%, Gemini 23%).
- All four experiment configs were re-run unchanged on each set
  (`run_experiment.py --golden ... --tag chatgpt|gemini`), 30 November 2026.
- `scripts/pool_results.py` then pooled per-question results: 270 questions (original +
  both) for embedding, retrieval and re-ranking; 200 (ChatGPT + Gemini) for chunking, whose
  original run predates per-question export. Same paired tests and decision rule as before
  (P4-4: winner needs a higher MRR with permutation p < 0.05, else the cheaper option wins).

## Verdict per decision

| Decision | On ChatGPT set | On Gemini set | Pooled | Holds? |
|---|---|---|---|---|
| Chunker: clause | Best MRR (0.636), p 0.075 vs recursive | 2nd (0.659); parent_child best (0.687) | clause 0.647 vs parent_child 0.651, **p 0.90 (tie)**; both beat recursive (p 0.020 / 0.010) | **Yes** - tie with parent_child, which sends 64% more text (8,115 vs 4,961 chars); the cheaper option wins |
| Embedder: arctic-embed-m | Best (0.666), p 0.40 | Best (0.755), p 0.004 | 0.740 vs bge-small 0.666, **p 0.0002** (passes Bonferroni); also beats bge-base (p 0.002) and Nomic (p 0.001) | **Yes, strengthened** |
| Retriever: dense | 6th of 9; weighted alpha 0.7 best (p 0.036) | 5th of 9; weighted alpha 0.7 best (p 0.34) | Nothing significantly better; best weighted alpha 0.7, 0.758 vs 0.740, p 0.13 | **Yes**, but weighted alpha 0.7 is the strongest challenger |
| Re-ranker: none | MiniLM-L12 best (0.721 vs 0.666), p 0.13 | MiniLM-L6 best (0.798 vs 0.755), p 0.14 | MiniLM-L12 0.777 vs 0.740, **p 0.051**; MiniLM-L6 p 0.055 | **Yes by the rule**, but only just |

## What changed

- **Arctic is now proven better than every other model**, not only the baseline. The
  embedding report could not separate it from BGE-base (p 0.099 on 70 questions); pooled
  it can (p 0.002).
- **Clause chunking's lead over LangChain's default roughly halved** on independent
  questions (+0.118 MRR on the original set, +0.062 pooled external), consistent with some
  author bias. It still beats the default, and ties parent-child at much lower context cost.
- **Withdrawn: "BM25 fusion significantly hurts Arctic."** On the original 70 questions four
  BM25 fusions were significantly worse than dense. On independent questions they were
  slightly *better* than dense, and pooled `hybrid_rrf` equals dense (0.738 vs 0.740,
  p 0.90). The original result was specific to that question set.
- **Withdrawn: "the biggest re-ranker did worst."** bge-reranker-base was last on the
  original set but mid-table on the independent ones; pooled it is not significantly
  different from MiniLM-L6 (p 0.12).
- **Strengthened: MMR hurts.** Every MMR variant is significantly worse pooled (p <= 0.002).
- **Strengthened: keyword search alone is worse.** BM25 (p 0.0001) and SPLADE (p 0.008)
  alone are significantly worse than dense pooled.
- **Prefixes matter:** Nomic with its prefixes beats Nomic without on the independent
  questions (MRR 0.653 vs 0.614, p 0.049).

## How well the final pipeline does on questions it was not designed with

| Question set | Hit@5 | MRR@10 | Hit@1 |
|---|---|---|---|
| Original (70) | 0.900 | 0.826 | 0.757 |
| ChatGPT (100) | 0.860 | 0.666 | 0.530 |
| Gemini (100) | 0.910 | 0.755 | 0.650 |
| Pooled (270) | 0.889 | 0.740 | 0.633 |

Getting the answer into the top 5 holds up (0.86-0.91); ranking it first is clearly harder
on independent questions. Dense retrieval has 257 of 270 answers in its top 10; 5 external
questions are missed by all nine retrieval methods.

## Decision

All four decisions stand under the pre-set rule (P4-10). Two challengers are now close to
the significance line on 270 questions and are carried into later work rather than dropped:
weighted fusion alpha 0.7 (pooled p 0.13; best on both external sets) and MiniLM
cross-encoder re-ranking (pooled p 0.051-0.055; +0.037 MRR, at 1.2-2.4 s per question on
CPU). Both will be re-tested in Phase 6 against answer-level metrics, where the question is
whether better ranking changes the final answer.

Pooled tables: `docs/experiments/results/pooled-*.md`. Per-set tables:
`docs/experiments/results/*__chatgpt.md`, `*__gemini.md`.
