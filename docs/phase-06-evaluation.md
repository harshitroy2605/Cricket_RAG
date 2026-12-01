# Phase 6: Answer evaluation (progress tracker)

**Status:** 🟡 In progress
**Goal:** Measure the final answers, not only retrieval: correct, faithful to the sources, correctly cited, and abstaining only when the rules do not cover the question. All 270 golden questions plus an unanswerable set.

## Checklist
- [x] Groq free-tier limits checked (Dec 2026): gpt-oss-120b 30 RPM, 1K RPD, 8K TPM, 200K TPD; limits are per model
- [x] Answer runner `scripts/run_answers.py`: resumable (append-only JSONL per tag), paced under RPM/TPM, stops cleanly on a daily limit, shared prompt cache so identical prompts are never re-sent
- [x] Rule-based scores (`rag/evaluation/answers.py`): retrieval hit, citation hit, citation precision, false abstention, uncited answers, invalid citations, format detection, tokens, latency
- [x] Unanswerable set `eval/golden/rules_unanswerable_v1.jsonl`: 30 questions (history, statistics, other competitions, other sports, predictions, general)
- [x] Format detection checked offline on all 270 golden questions: 0 wrong; 88 name no format (search all books)
- [ ] User machine: pilot (first 10 questions of each set) to measure real tokens per answer
- [ ] Decide the budget plan from the pilot numbers
- [ ] Baseline run on 270 + 30
- [ ] LLM judge for correctness and faithfulness, checked against a hand-graded sample
- [ ] Answer-level re-test: weighted fusion alpha 0.7, MiniLM re-ranking, whole-clause context, prompt alternatives
- [ ] Report

## Decisions
| # | Decision | Reason |
|---|---|---|
| P6-1 | Evaluate with the format read from the question (`--format-mode detected`), as real users experience it; `gold` mode kept for comparison | Experiments 1-4 used the golden label, which users never supply |
| P6-2 | When a question names no format, a source from any rule book that states the evidence counts as correct | Every book is searched; the rule text is the same wherever it appears |
| P6-3 | Cache answers by a hash of model + full prompt | Temperature 0: a variant that retrieves the same 5 chunks would send an identical prompt, so it reuses the answer and spends no tokens |
| P6-4 | Measure tokens in a pilot before planning the full run | The daily token limit (200K) is the binding constraint; tokens per answer (including reasoning) was not known |
