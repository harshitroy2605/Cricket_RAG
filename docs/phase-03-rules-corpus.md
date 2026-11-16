# Phase 3: Rule-book corpus and chunking experiment (progress tracker)

**Status:** ✅ Complete (winner: `clause`)
**Goal:** Official rule documents → clean text → SIX chunking strategies → one Qdrant collection each → measured against a golden question set, tracked in MLflow.

## Checklist
- [x] Source manifest, typed loader, download script (4 ICC documents; MCC deferred)
- [x] Text extraction inspected and cleaned (`rag/loading.py`); PDF → Markdown loader (pymupdf4llm, OCR off)
- [x] Component architecture: `src/third_umpire/rag/{chunking,embedding,indexing,evaluation}` with a strategy registry
- [x] Six chunking strategies: fixed_token, recursive, markdown_header, semantic (own implementation), clause, parent_child
- [x] Golden set `eval/golden/rules_v1.jsonl`: 70 questions (40 general, 30 format-specific), evidence verified in documents
- [x] Evaluation: strategy-agnostic relevance (evidence phrase), Hit@1/5, MRR@10, nDCG@5, speed, context size
- [x] MLflow tracking (local sqlite store); experiment config `experiments/chunking.yml`; runner script
- [x] 32 tests passing offline; dry run of all six strategies on the real PDFs (fake embeddings, in-memory Qdrant)
- [x] User machine: files in place, tests pass, golden set validated
- [x] User machine: Qdrant up; full experiment run with real BGE-small embeddings (2026-11-15)
- [x] Findings written in `docs/experiments/chunking.md`

## Documents (planned)
| Document | Issuer | Applies to | Effective | Status |
|---|---|---|---|---|
| Laws of Cricket, 2017 Code 4th Edition (2026) — PDF | MCC | All cricket | from 2026-10-01 | In manifest |
| Laws of Cricket, 2017 Code 3rd Edition (2022) — DOCX | MCC | All cricket | 2022-10-01 → 2026-09-30 | In manifest (historic rules) |
| Changes to Laws for 2026 edition, explained | MCC | Reference (what changed) | 2026-10-01 | In manifest |
| ICC Men's Test Match Playing Conditions | ICC | Men's Tests | series from 2026-10-01 | In manifest (title verified) |
| ICC Men's Four-Day Test Match Playing Conditions | ICC | Men's 4-day Tests | series from 2026-10-01 | In manifest (title verified) |
| ICC Men's One-Day International Playing Conditions | ICC | Men's ODIs | series from 2026-10-01 | In manifest (title verified) |
| ICC Men's Twenty20 International Playing Conditions | ICC | Men's T20Is | series from 2026-10-01 | In manifest (title verified) |

## Chunk statistics (dev workspace, dry run)
| Strategy | Chunks | Median chars | Context chars @5 | Chunking time |
|---|---|---|---|---|
| fixed_token* | 837 | 1,476 | 7,442 | 1.6 s |
| recursive | 1,452 | 953 | 4,363 | 0.1 s |
| markdown_header | 1,538 | 638 | 3,673 | 110 s (PDF→Markdown, cached after) |
| semantic* | 1,202 | 889 | 4,290 | 0.6 s |
| clause | 1,859 | 505 | 3,575 | 0.1 s |
| parent_child | 3,354 children | 356 (children) | 8,330 (parents) | 0.1 s |

\* dry run used a whitespace tokenizer / fake embeddings; real numbers come from the user-machine run.

### Earlier clause-only statistics
| Document | Clause chunks | Baseline chunks |
|---|---|---|
| Test PC | 464 | 384 |
| Four-day Test PC | 464 | 382 |
| ODI PC | 467 | 388 |
| T20I PC | 464 | 384 |
| **Total** | **1,859** (median ~500 chars) | **1,540** |

## Decisions
| # | Decision | Reason |
|---|---|---|
| P3-1 | A source manifest is the single source of truth for documents | Reproducible downloads; metadata (issuer, format, dates) defined once, attached to every chunk |
| P3-3 | Include the 2022 Laws; every chunk carries effective_from/effective_to | Temporal versioning: answer "what was the rule in 2024?" correctly |
| P3-4 | Manifest validated by pydantic (dates, issuers, unique ids, supersedes links) | Bad metadata fails at load, not as mislabelled chunks |
| P3-5 | Downloads verified by magic bytes and SHA-256 | Catch HTML error pages saved as PDFs; detect silent source changes |
| P3-6 | Chunk = one level-2 sub-clause (e.g. 21.1) with its descendants; long ones split at level-3 items | One chunk = one rule; clause numbers kept for citation |
| P3-7 | Breadcrumb prefix on every chunk ("... > 21 No Ball > 21.1 Mode of delivery") | Contextual chunk headers: chunk is self-explanatory to the embedder and the LLM |
| P3-8 | Max 1,500 chars per chunk | BGE-small truncates beyond 512 tokens |
| P3-9 | Drop langchain-community; own FastEmbed `Embeddings` wrapper and per-page baseline loader | langchain-community is being sunset |
| P3-10 | FastEmbed (ONNX, CPU) for dense BGE-small and sparse BM25 | No PyTorch download; native hybrid in Qdrant |
| P3-11 | ~~Two collections~~ → one collection per strategy (`chunk_<name>`) | Controlled comparison of six strategies |
| P3-12 | Six strategies in a registry, selected by name from YAML | Each strategy is a reviewable module; experiments are config, not code |
| P3-13 | Relevance judged by verbatim evidence phrase + accepted documents | Works for any chunker (no shared section ids needed) |
| P3-14 | Dense retrieval only in the chunking experiment | Isolate chunking; hybrid search is a Phase 4 variable |
| P3-15 | MLflow (local sqlite) for experiment tracking | Industry-standard run tracking; params, metrics, artifacts per run |
| P3-16 | Semantic chunker implemented from scratch | Shows the algorithm; avoids depending on experimental packages |
| P3-2 | Raw PDFs in `data/raw/rules/`, never edited | Same bronze principle as Phase 2 |

## Issues encountered
| Date | Issue | Fix |
|---|---|---|
| 2026-11-13 | Sub-clauses undetected: `.rstrip()` removed the tab after "21.1" | Strip only spaces/CR |
| 2026-11-13 | Duplicate appendix breadcrumbs; lowercased acronyms; sentence taken as title; wrapped titles split; page_end off by one | Fixed; each covered by a unit test |
| 2026-11-13 | Fallback overlap larger than tiny chunk sizes | Overlap = min(150, 10% of max) |
| 2026-11-13 | Local variable shadowed imported `baseline_chunks` (caught by ruff F811) | Renamed |
| 2026-11-09 | lords.org connection timed out (WinError 10060); script stopped at first failure | Script now retries with backoff, continues past failures, summarises, supports manual browser download |
| 2026-11-09 | Root cause: Airtel's DNS filter (RPZ) maps www.lords.org to restricted.rpz.airtelspam.com (13.127.247.216); Google DNS returns the real address 128.199.66.255 | Use a public DNS resolver (1.1.1.1 / 8.8.8.8) for the download |
| 2026-11-12 | IPv4 DNS switched to 1.1.1.1/8.8.8.8 but lords.org still resolved to airtelspam | User chose not to change network settings; DNS reset to default. MCC documents to be obtained another way (e.g. phone on mobile data) or added later |
| 2026-11-14 | Restructured into `rag/` package; six strategies, golden set (70 q), evaluation + MLflow runner, 32 tests. |
| 2026-11-13 | Loader, clause splitter, baseline, embeddings wrapper, Qdrant store, build/index scripts, docker-compose and tests (15 passing) written. |
| 2026-11-13 | MCC documents deferred (`enabled: false`); proceeding with the 4 ICC documents | lords.org unreachable on Airtel and Jio |
| 2026-11-13 | MCC links failed on other networks too | Two causes: (1) the 2026 Laws URL contains parentheses, which broke the clickable chat link; (2) MCC had published newer file versions. Manifest updated with the current URLs from MCC's announcement page |

## Changelog
| Date | Change |
|---|---|
| 2026-11-09 | Download script hardened (retries, continue-on-failure, manual fallback). |
| 2026-11-09 | All ICC URLs collected and titles verified; manifest, loader, download script and tests written. 2022 Laws (DOCX) added for historic rules. |
| 2026-11-09 | Phase 3 started; MCC 2026 Laws URL located; ICC URLs to be collected. |
