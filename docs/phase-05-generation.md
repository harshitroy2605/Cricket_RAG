# Phase 5: Generation (progress tracker)

**Status:** 🟡 In progress
**Goal:** Turn retrieved rules into a grounded, cited answer: the LLM reads the top 5 chunks, answers only from them, cites the clause it used, and says when the rules do not cover the question.

## Checklist
- [x] Five-day vs four-day Test filter: questions naming a variant search only that rule book (`rag/retrieval/filters.py`), on by default in the experiment engine (`variant_filter`)
- [x] User machine: dense retrieval re-run on all three question sets with the filter (commit `dc6db9b`). Pooled 270: Hit@1 0.633 → 0.648, Hit@5 0.889 → 0.904, MRR 0.740 → 0.753; every set improved. 23 questions name a variant (4 / 10 / 9); top-5 hits among them 19 → 23. Other questions get an identical search, so they cannot change. Per-question win/loss not checked (files not received)
- [x] Answer chain built (`rag/generation/`): prompt `grounded_v1` + Groq `gpt-oss-120b` via `langchain-groq`, numbered sources, citation check, abstention; CLI `scripts/ask.py`; production settings in `config/pipeline.yml`; 6 offline tests
- [x] Runtime format detection from the question (`detect_format`); no single format means search all formats
- [x] Optional whole-clause context (`expand_sections`, off by default until measured)
- [x] User machine: first live answers (3 smoke questions). Underarm T20I: correct, cites 21.1 (21.1.2 says underarm not permitted). Five-day overs: 90, cites Test 12.7 (12.7.1.1), variant filter worked. 2011 World Cup: exact abstention. Fixed after: model used markdown bold and wrote the clause number after the citation, so prompt rule 8 now requires plain text with bracket citations only
- [ ] Note: one CLI call measured retrieval ~0.9 s vs 33-39 ms p50 in experiments; the CLI loads the embedding model on every run (not measured separately yet; the server in Phase 7 should load it once)
- [ ] Prompt-strategy experiment (several prompts, same retrieval), tracked in MLflow

## Decisions
| # | Decision | Reason |
|---|---|---|
| P5-1 | Narrow Test questions that name "five-day" or "four-day" to that rule book; plain "Test" questions search both | Both rule books are tagged `test`; the five-day overs question retrieved the four-day rule (98 overs instead of 90) in 8 of 9 strategies. Uses the existing `variant` tag (four-day = `four_day`, standard Test = none), so no re-indexing is needed |
| P5-2 | The answer step reads all 5 chunks and cites the one it used, never just the first | On independent questions the right rule is in the top 5 for 89% but first for only 63% |
| P5-4 | Plain-text answer with inline [n] citations, not provider structured output | Works with any chat model; reports conflict on gpt-oss JSON-schema support via Groq/LangChain; every [n] is checked against the sources given, invalid ones are reported |
| P5-5 | Real users get the format detected from the question; "Test" only counts when capitalised; two or no formats means no format filter | The experiments used the golden set's format label, which a real user does not provide |
| P5-6 | Production pipeline is a config file that resolves to the experiment's Qdrant collection | Same chunker + embedder + sparse settings give the same collection name (`clause__snowflake-arctic-embed-m__260c6d88e7`), so the app reuses the measured index |
| P5-3 | All three question sets (original, ChatGPT, Gemini) are the standard test for every later change | Prevents the author bias found in the independent validation from returning |
