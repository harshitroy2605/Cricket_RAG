# Phase 5: Generation (progress tracker)

**Status:** 🟡 In progress
**Goal:** Turn retrieved rules into a grounded, cited answer: the LLM reads the top 5 chunks, answers only from them, cites the clause it used, and says when the rules do not cover the question.

## Checklist
- [x] Five-day vs four-day Test filter: questions naming a variant search only that rule book (`rag/retrieval/filters.py`), on by default in the experiment engine (`variant_filter`)
- [ ] User machine: dense retrieval re-run on all three question sets with the filter; compare with the unfiltered runs
- [ ] Answer chain: prompt + Groq `gpt-oss-120b` via LangChain, reads all 5 chunks, clause citation, abstention
- [ ] Optional neighbouring sub-clauses as extra context
- [ ] Prompt-strategy experiment (several prompts, same retrieval), tracked in MLflow

## Decisions
| # | Decision | Reason |
|---|---|---|
| P5-1 | Narrow Test questions that name "five-day" or "four-day" to that rule book; plain "Test" questions search both | Both rule books are tagged `test`; the five-day overs question retrieved the four-day rule (98 overs instead of 90) in 8 of 9 strategies. Uses the existing `variant` tag (four-day = `four_day`, standard Test = none), so no re-indexing is needed |
| P5-2 | The answer step reads all 5 chunks and cites the one it used, never just the first | On independent questions the right rule is in the top 5 for 89% but first for only 63% |
| P5-3 | All three question sets (original, ChatGPT, Gemini) are the standard test for every later change | Prevents the author bias found in the independent validation from returning |
