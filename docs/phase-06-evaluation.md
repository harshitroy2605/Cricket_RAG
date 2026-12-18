# Phase 6: Answer evaluation (progress tracker)

**Status:** 🟡 In progress
**Goal:** Measure the final answers, not only retrieval: correct, faithful to the sources, correctly cited, and abstaining only when the rules do not cover the question. All 270 golden questions plus an unanswerable set.

## Checklist
- [x] Groq free-tier limits checked (Dec 2026): gpt-oss-120b 30 RPM, 1K RPD, 8K TPM, 200K TPD; limits are per model
- [x] Answer runner `scripts/run_answers.py`: resumable (append-only JSONL per tag), paced under RPM/TPM, stops cleanly on a daily limit, shared prompt cache so identical prompts are never re-sent
- [x] Rule-based scores (`rag/evaluation/answers.py`): retrieval hit, citation hit, citation precision, false abstention, uncited answers, invalid citations, format detection, tokens, latency
- [x] Unanswerable set `eval/golden/rules_unanswerable_v1.jsonl`: 30 questions (history, statistics, other competitions, other sports, predictions, general)
- [x] Format detection checked offline on all 270 golden questions: 0 wrong; 88 name no format (search all books)
- [x] User machine: pilot, 40 questions (commit `bd79702`). Mean tokens per answer: original 1,656, ChatGPT 2,126, Gemini 2,043, unanswerable 1,000; generation p50 0.9 s
- [x] Pilot diagnosis (all 40 answers read): the 8 "uncited" answers all cited in gpt-oss's own format (【2】, 【1†18.3.1】), so they were grounded; the parser now reads both forms. With the fix, the model cited the evidence chunk in 28/28 answers where retrieval found it. One unanswerable question (2019 World Cup final) was answered from memory ("decided by a Super Over"), the only ungrounded answer
- [x] Grounding guard in the answer step: no valid citation, or a number not found in the cited sources -> one retry with the reason -> otherwise the fixed refusal. Offline on the 40 pilot answers: flags only the 2019 answer, 0 false alarms
- [x] Budget plan (free): answers on gpt-oss-120b at <=200K tokens/day (~3 days for 300 questions); judge on qwen/qwen3.8-27b with its own 200K/day, in parallel; prompt and judge caches; dev subset for prompt work, full set for finalists
- [x] User machine: pilot2 with the guard (cache reused, 1 new call): citation hit 28/28 where retrieved, 0 uncited answers, 10/10 unanswerable refused; the 2019 answer was retried and the model then refused by itself
- [x] Judge built (`rag/evaluation/judge.py`, `scripts/run_judge.py`): claims + correctness as JSON, faithfulness against cited sources only, refusals scored by rule, verdict cache; hand-grading sheet and agreement/kappa (`scripts/grading.py`)
- [x] User machine: pilot2 judged with judge_v1 (commit `e96a361`): 28/30 answerable correct (both misses are retrieval misses: "six", back foot), faithfulness 1.0, 10/10 unanswerable handled; 769 judge tokens per verdict
- [x] Hand grading of 29 answers vs judge_v1: correctness agreement 0.828 (kappa 0.26), faithfulness agreement 0.966 (kappa 0.00, one disagreement on lopsided labels). All 5 correctness disagreements: human "partial", judge "correct": answers omitted conditions that could change the answer (e.g. x002: no drinks break when a T20I is reduced to 14 overs or less)
- [x] Grading standard written down (P6-7) and put into the judge (judge_v2: all retrieved sources shown, missing conditions named) and the answer prompt (grounded_v2)
- [x] User machine: pilot2 judged with judge_v2 (commit `278c0c0`): agreement with the 29 human grades 0.862 (kappa 0.458, was 0.26). The 4 remaining disagreements (g002, g005, x003, gemini-x009): the grader wants closely related rules from the same clause, not only conditions that change the answer
- [x] grounded_v2 vs v1 on the 40 pilot questions: 27/30 correct each, 1 win (x002 now states the 14-over and referee-cancellation conditions), 1 loss (g008 quoted the "trapped between" sub-clause instead of "lodges in"), McNemar p = 1.0; +6% tokens (1,844 vs 1,732). Too few questions with hidden conditions to tell
- [x] Answer format chosen by the user (P6-8): direct answer, then an optional "Related:" line with up to two cited rules from the same clause (prompt grounded_v3). Judge unchanged (judge_v2): correctness on the standard of P6-7, every claim incl. the Related line checked for faithfulness
- [x] Fixed splits (`eval/golden/splits.json`, seed 13): pilot 40 (used to build guard and standard), dev 70 (60 answerable + 10 unanswerable: choices are made here), test 190 (final report only)
- [x] User machine: dev-v1 complete (70): 51/60 correct (0.85), 5 partial, 4 incorrect; faithfulness 0.977 (3 answers with an unsupported interpretive claim, which the number guard cannot catch); 10/10 unanswerable refused; 1,814 tokens/answer
- [x] dev-v3 stopped twice on a requests-per-day 429 after ~100 and then 12 requests (message truncated; cause not yet known). On the 41 questions done: v3 correct where v1 was not 3, the reverse 2, McNemar p = 1.0; faithfulness 0.979 vs 0.977; +16% tokens (2,209 vs 1,911); Related line in 35/41 answers, often restating the answer; 1 Related line without a citation, 1 clause number written as a citation
- [x] Code fixes, no token cost: drop clause numbers written as citations and Related lines that cite nothing; print the provider's full limit message; `scripts/groq_limits.py` reads the account's real limits
- [ ] User machine: finish dev-v3 (19 Gemini + 10 unanswerable); then the decision. v3 is adopted unless it is less correct, adds unsupported claims, or costs much more (the format is a product decision; the run checks it does no harm)
- [ ] Final run on the test split with the chosen prompt; report pilot, dev and test separately
- [ ] Answer-level re-test: weighted fusion alpha 0.7, MiniLM re-ranking, whole-clause context, prompt alternatives
- [ ] Report

## Decisions
| # | Decision | Reason |
|---|---|---|
| P6-1 | Evaluate with the format read from the question (`--format-mode detected`), as real users experience it; `gold` mode kept for comparison | Experiments 1-4 used the golden label, which users never supply |
| P6-2 | When a question names no format, a source from any rule book that states the evidence counts as correct | Every book is searched; the rule text is the same wherever it appears |
| P6-3 | Cache answers by a hash of model + full prompt | Temperature 0: a variant that retrieves the same 5 chunks would send an identical prompt, so it reuses the answer and spends no tokens |
| P6-5 | Grounding guard: no citation or an unsupported number -> retry once with the reason -> refuse | A prompt cannot guarantee answers come only from the documents; a code check before the user sees the answer can. Numbers are checked because a remembered number is the most harmful ungrounded answer |
| P6-6 | Judge model: qwen/qwen3.8-27b on Groq | A different model family from the generator (self-preference bias), its own free daily quota (the account's limits page lists 30 RPM, 1K RPD, 8K TPM, 200K TPD); trusted only after comparison with hand grading |
| P6-7 | Grading standard: an answer is complete only if it states every condition or exception in the rules that could change the answer in the situation the question describes or leaves open (e.g. a reduced match when full length is not stated); related rules that would not change the answer are optional. Faithfulness concerns only whether claims are in the cited sources, not whether they answer the question | Set by the human grader after the first calibration; the judge and the answer prompt must share one standard |
| P6-8 | Answer format: direct answer, then an optional "Related:" line (at most two closely related rules from the same clause, cited). Choices made on a fixed dev split; the test split is used only for the final report | The grader wants related rules; a separate line keeps the direct answer short on WhatsApp. Separate dev and test splits stop the prompt being fitted to the questions it is reported on |
| P6-4 | Measure tokens in a pilot before planning the full run | The daily token limit (200K) is the binding constraint; tokens per answer (including reasoning) was not known |
