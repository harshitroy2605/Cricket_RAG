# Third Umpire 🏏

A cricket assistant built as a **RAG engineering showcase**: every component of the
retrieval pipeline exists in several interchangeable implementations, and each choice
is decided by a measured experiment rather than by default.

1. **Historical Q&A** over 11.7M ball-by-ball records (dbt + DuckDB)
2. **Rule book** grounded in the ICC playing conditions (RAG over Qdrant)
3. **Claim checking** against historical data, with the evidence shown

> ⚠️ Third Umpire describes the past. It does not predict match outcomes and is not for betting or fantasy games.

## Architecture

```
Cricsheet JSON ──► dbt (bronze → silver → gold) ──► DuckDB ──┐
                                                             ├──► agent (LangGraph) ──► API
ICC PDFs ──► loading ──► chunking ──► embedding ──► Qdrant ──┘
                          (6 strategies)        (per-strategy collections)
                                   ▲
              golden questions ────┴──► evaluation ──► MLflow
```

## RAG components

Each component type lives in its own package behind a common interface, with a registry
so experiments select implementations by name from a YAML config.

| Component | Implementations | Package |
|---|---|---|
| Loading | PDF → clean text (PyMuPDF); PDF → Markdown (pymupdf4llm) | `src/third_umpire/rag/loading.py` |
| **Chunking** | `fixed_token` · `recursive` · `markdown_header` · `semantic` · `clause` · `parent_child` | `src/third_umpire/rag/chunking/` |
| **Embedding** | 8 CPU models via FastEmbed (static, MiniLM, BGE small/base, Arctic, Granite, Nomic) with model-specific prefixes; BM25 and SPLADE sparse encoders | `src/third_umpire/rag/embedding/` |
| Indexing | Qdrant named vectors (`dense` + `bm25` + `splade`), format filters, collections cached by config fingerprint | `src/third_umpire/rag/indexing/` |
| **Retrieval** | `dense` · `sparse` (BM25/SPLADE) · `hybrid` (RRF/DBSF in Qdrant) · `weighted` (own alpha fusion) | `src/third_umpire/rag/retrieval/` |
| **Re-ranking** | `none` · `mmr` (own) · `cross_encoder` (MiniLM L6/L12, Jina turbo, BGE base) | `src/third_umpire/rag/reranking/` |
| Evaluation | Golden set, strategy-agnostic relevance, Hit@k / MRR / nDCG, Wilson intervals, McNemar test, one experiment engine, MLflow | `src/third_umpire/rag/evaluation/` |

## Experiments

| # | Question | Write-up |
|---|---|---|
| 1 | Which chunking strategy retrieves best, at what cost? **Winner: clause** (Hit@5 0.87, MRR 0.72) | [docs/experiments/chunking.md](docs/experiments/chunking.md) |
| 2 | Which embedding model, at what CPU cost? **Winner: arctic-embed-m** (MRR 0.83 vs 0.72, p 0.006) | [docs/experiments/embedding.md](docs/experiments/embedding.md) |
| 3 | Dense, sparse or hybrid retrieval, and how to fuse? **Winner: dense** (no fusion significantly better with Arctic; dense+SPLADE best MRR 0.848, p 0.25) | [docs/experiments/retrieval.md](docs/experiments/retrieval.md) |
| 4 | Does re-ranking the top 20 pay for its latency? **No re-ranker** (none significantly better; 1.1–7.2 s per question on CPU) | [docs/experiments/reranking.md](docs/experiments/reranking.md) |

All four decisions were re-tested on 200 questions written independently by ChatGPT and Gemini and hold ([independent validation](docs/experiments/independent-validation.md)). Each experiment changes one component and holds the rest fixed; experiments run in order and each adopts the previous winners.

## Quick start

```bash
uv sync                                   # Python 3.12 env with all dependency groups
cp .env.example .env
uv run pytest                             # offline test suite

# stats database
uv run python scripts/download_data.py
cd transform && uv run dbt build && cd ..

# rule-book RAG
uv run python scripts/download_rules.py
docker compose up -d qdrant
uv run python scripts/validate_golden.py
uv run python scripts/run_experiment.py experiments/chunking.yml   # or embedding / retrieval / reranking
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Repository layout

```
src/third_umpire/
  config.py, sources.py        settings; typed source manifest
  rag/                         RAG components (see table above)
transform/                     dbt project: bronze / silver / gold models + tests
experiments/                   experiment configs (YAML)
eval/golden/                   golden question sets (answer keys)
eval/results/                  experiment result tables (CSV)
scripts/                       downloads, validation, experiment runners
docs/                          progress trackers and experiment write-ups
tests/                         pytest suite (runs offline)
```

## Data and attribution

Match data from [Cricsheet](https://cricsheet.org), used under its stated licence (attribution required).
ICC Playing Conditions are © International Cricket Council; they are indexed for retrieval and quoted
only in short excerpts with citations. The golden set contains short verbatim phrases used as an answer key.
