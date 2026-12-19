# Third Umpire: Cricket RAG + Stats Agent (progress tracker)

Historical Q&A over ball-by-ball data · rule book (MCC Laws + format playing conditions) · evidence-backed claim checking. No predictions or betting.

## Project principle (applies to every decision)
**Build with the tools and patterns that industry job descriptions ask for, and understand the concept behind each.** No project-specific workarounds when a standard tool or pattern exists. Every choice is recorded with the industry concept it demonstrates.

## Target stack (revised 2026-11-08)
| Layer | Tool / pattern | Industry concept |
|---|---|---|
| Data pipeline | ELT + medallion (bronze/silver/gold) with **dbt-core + dbt-duckdb** | Modular SQL models, lineage, data tests, docs |
| Analytical store | DuckDB | Columnar OLAP |
| RAG framework | **LangChain** (loaders, splitters, retrievers, chat models) | Standard RAG building blocks |
| Agent | **LangGraph** | Stateful agent graphs, tool calling, guard nodes |
| Vector DB | **Qdrant** (Docker locally; Qdrant Cloud free tier for deploy) | Hybrid dense+sparse search, RRF fusion, payload filtering |
| Re-ranking | Cross-encoder via LangChain | Two-stage retrieval |
| Structured Q&A | Text-to-SQL over gold marts, with guardrails | Structured + unstructured routing |
| LLM | Groq free tier (gpt-oss-120b) via `langchain-groq` | Provider-agnostic model integration |
| Evaluation | **RAGAS** + golden dataset | Faithfulness, context precision/recall |
| Observability | **Langfuse** | LLM tracing, cost/latency monitoring |
| API | FastAPI (async, Pydantic, streaming) | Production LLM serving |
| Packaging | Docker + docker-compose | Multi-service local stack |
| CI/CD | GitHub Actions → GHCR → Azure Container Apps | Automated test/eval gates and deploys |
| Stretch | Terraform/Bicep, Dagster/Prefect, Streamlit UI | IaC, orchestration, demo UI |

## Project parts
| Part | Goal | Status |
|---|---|---|
| **1. RAG** | A complete, deployed rules Q&A service: retrieval, grounded generation with citations, abstention, answer-level evaluation, API, container, Azure deploy, **public WhatsApp bot** | 🟡 In progress (generation done, evaluation in progress) |
| 2. Agent + MCP | LangGraph agent; tools exposed over MCP: rules RAG, stats text-to-SQL (sqlglot guardrails), claim checker; served through the same WhatsApp bot | ⚪ Pending |
| 3. Evals | Full evaluation suite: RAGAS-style metrics, LLM-as-judge with calibration, regression gates in CI | ⚪ Pending |
| 4. Harness | Agent harness: tracing (Langfuse), cost/latency budgets, guardrails, red-team cases | ⚪ Pending |

## Part 1 phase status
| Phase | Status | Doc |
|---|---|---|
| 0. Setup | ✅ Complete | `phase-00-setup.md` |
| 1. Data acquisition and exploration | ✅ Complete | `phase-01-data.md` |
| 2. Data pipeline: dbt medallion on DuckDB (feeds Part 2 text-to-SQL) | ✅ Complete | `phase-02-stats-engine.md` |
| 3. Rules corpus + chunking experiment (6 strategies, MLflow) | ✅ Complete (winner: clause) | `phase-03-rules-corpus.md` |
| 4. Retrieval experiments: embedding, retrieval, re-ranking | ✅ Complete (clause → arctic-embed-m → dense, no re-ranker) | `phase-04-retrieval.md` |
| 5. Generation: metadata fix (five-day vs four-day Test), prompt + LLM via LangChain, clause citations, abstention when rules don't cover it | ✅ Complete | `phase-05-generation.md` |
| 6. Answer-level evaluation: correctness, faithfulness, citation accuracy, abstention; grounding guard; judge calibrated against hand grading; prompt-strategy experiment | 🟡 In progress (runner, guard, judge built; pilot done) | `phase-06-evaluation.md` |
| 7. Serving: FastAPI service, WhatsApp Cloud API webhook (reply sent in the background), per-user rate limits, daily LLM budget guard, privacy (hashed phone numbers), container | 🟡 In progress (service built) | `phase-07-serving.md` |
| 8. CI (tests + retrieval regression check), Azure Container Apps deploy (scale to zero), public WhatsApp launch | ⚪ Pending | — |

Part 1 is done only when anyone can message the WhatsApp bot and get cited, evaluated answers from the Azure deployment; nothing in phases 5–8 moves to later parts. Parts 3–4 extend evaluation and harnessing to the agent.

## Decision log
| # | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-11-07 | Name: Third Umpire | Reviews claims against evidence |
| D2 | 2026-11-07 | ~~Hand-rolled RAG core~~ → **superseded by D6** | |
| D3 | 2026-11-07 | Cricsheet as the match data source | Open licence; ESPNcricinfo prohibits scraping |
| D4 | 2026-11-07 | Host on Azure Container Apps | Monthly free grant persists; AWS Free plan closes after 6 months |
| D5 | 2026-11-07 | LLM: Groq free tier, gpt-oss-120b | Free, strong tool calling |
| D6 | 2026-11-08 | LangChain + LangGraph for RAG and agent | Most-requested frameworks in current AI/RAG job descriptions |
| D7 | 2026-11-08 | Qdrant replaces FAISS + hand-rolled BM25 | Industry vector DB; native hybrid search and payload filters; free self-host + free cloud tier |
| D8 | 2026-11-08 | dbt medallion (ELT) replaces the Python loader and custom checks | Standard data-transformation tool; data tests and lineage built in |
| D9 | 2026-11-08 | RAGAS for evaluation, Langfuse for tracing | Standard RAG eval metrics and LLM observability |
| D10 | 2026-11-08 | Frameworks for orchestration; core RAG components built by hand and plugged into LangChain interfaces (custom splitter, embeddings wrapper, retriever, re-ranker), each compared with the LangChain default in an ablation table | Shows framework fluency plus the ability to build and tune each component |
| D11 | 2026-11-08 | Fine-tune the embedding model (and optionally the re-ranker) on cricket-rules Q&A pairs; compare with the base model | Demonstrates model adaptation, not just API use |
| D13 | 2026-11-14 | Every RAG component type (chunking, retrieval, re-ranking, ...) gets several implementations behind one interface, compared in a tracked experiment | Shows understanding and use of each technique; recruiter-readable repo structure |
| D14 | 2026-11-14 | MLflow for experiment tracking | Industry-standard; appears in ML/MLOps job descriptions |
| D15 | 2026-11-16 | Component experiments run in sequence (chunker → embedder → retriever → re-ranker), each fixing the previous winners; a winner needs p < 0.05 in a paired test on MRR (permutation test), or else the cheaper option wins | Affordable greedy search with attributable results and honest statistics |
| D17 | 2026-12-02 | The public interface is a WhatsApp bot (Meta WhatsApp Cloud API, official only), part of Part 1; the Part 2 agent later answers through the same bot | The project goal is a public bot; the channel is part of a finished RAG product |
| D18 | 2026-12-02 | Public launch needs usage guards: per-user rate limit, daily LLM budget guard with a polite fallback message, answer cache; the full Phase 6 evaluation runs before launch | Free Groq limits (200K tokens/day for gpt-oss-120b, about 100 answers/day measured) are shared by evaluation and users |
| D16 | 2026-11-23 | Project split into 4 parts: RAG, agent + MCP, evals, harness. Part 1 must ship complete (generation, answer eval, API, deploy); stats text-to-SQL and claim checking move to Part 2 as MCP tools | Keeps the RAG a finished product on its own; tool use belongs with the agent |
| D12 | 2026-11-08 | dbt Core 1.12 rather than dbt v2 | v2 is new (Sept 2026) with DuckDB feature gaps; v1 is what most teams run |

## Budget-tier reference (for client proposals)
| Component | Tier 0 Free (ours) | Tier 1 Small client | Tier 2 Growth | Tier 3 Enterprise |
|---|---|---|---|---|
| LLM | Groq free, gpt-oss-120b | Cheap hosted API model | Strong router + cheap writer, caching | Azure OpenAI / Bedrock, private networking |
| Embeddings | bge-small local | bge-base / hosted small | Hosted large / multilingual | Fine-tuned |
| Vector store | FAISS file | Qdrant small / pgvector | Managed Qdrant / Pinecone / Azure AI Search | Azure AI Search / OpenSearch + RBAC |
| Re-ranker | MiniLM cross-encoder | bge-reranker-base | Hosted rerank API | Fine-tuned |
| Structured data | DuckDB | Postgres | Postgres + MVs / ClickHouse | Warehouse |
| Data source | Cricsheet + public docs | Same | Licensed data feed | Official partnership |
| Hosting | ACA scale-to-zero | ACA min 1 replica | Multi-replica + Redis | AKS, multi-region |
| Observability | Logs + JSONL traces | Langfuse | Langfuse/LangSmith + App Insights | Enterprise APM, audit |
| Evaluation | Own harness + LLM judge | + RAGAS/DeepEval | CI-gated evals | + human review |

## Changelog
| Date | Change |
|---|---|
| 2026-12-17 | Grading standard set (P6-7): answers must include every condition that could change the answer; judge_v2 and prompt grounded_v2. |
| 2026-12-02 | Goal confirmed: Azure-hosted public WhatsApp bot (D17, D18). Phase 5 complete; Phase 6 pilot, grounding guard and judge built. |
| 2026-11-30 | Independent validation (ChatGPT + Gemini questions): all Phase 4 decisions hold. Phase 5 started: five-day/four-day Test filter (P5-1). |
| 2026-11-23 | Roadmap split into four parts (D16): RAG, agent + MCP, evals, harness. |
| 2026-11-18 | Phase 4 complete: embedding winner arctic-embed-m; retrieval winner dense; no re-ranker (none significant; cross-encoders 1.1–7.2 s on CPU). |
| 2026-11-16 | Phase 3 complete (clause wins). Phase 4 built: generic experiment engine, embedding/retrieval/re-ranking components (D15). |
| 2026-11-14 | Phase 3 rebuilt as a six-strategy chunking experiment with MLflow (D13, D14). |
| 2026-11-09 | Phase 2 complete on full data (58/58 tests, sanity check vs real records). |
| 2026-11-08 | Phase 2 rebuilt in dbt (58 checks, scale-tested). D10–D12 recorded. |
| 2026-11-08 | Stack revised to industry-standard tools (D6–D9); principle recorded. Phase 2 reworked as a dbt medallion pipeline. |
| 2026-11-08 | Phase 1 complete; Phase 2a ingestion code ready. |
| 2026-11-08 | Phase 0 complete. |
| 2026-11-07 | Plan created. Docs switched to progress-tracking only. |
