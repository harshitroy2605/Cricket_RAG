# Experiment 2: embedding models

**Question:** which embedding model retrieves the right rule most often, and what does
each cost in speed, memory and vector storage on a free CPU-only host?

## Controlled setup

Only the embedding model changes.

| Held constant | Value |
|---|---|
| Chunking | `clause`, max 1,500 chars (winner of experiment 1) |
| Retrieval | Dense, top 10, Qdrant cosine similarity |
| Re-ranking | None |
| Relevance | Chunk is from an accepted document and contains >= 80% of the verbatim evidence phrase |
| Questions | `eval/golden/rules_v1.jsonl`: 70 questions (40 general, 30 format-specific), filtered by format |
| Statistics | 95% Wilson interval on Hit@5; exact McNemar test (paired, same questions) against the baseline |

Config: [`experiments/embedding.yml`](../../experiments/embedding.yml) ·
component: [`rag/embedding/`](../../src/third_umpire/rag/embedding/) ·
runner: [`scripts/run_experiment.py`](../../scripts/run_experiment.py)

## Candidates

All run on CPU through FastEmbed (ONNX Runtime), so any of them can be served on the free tier.

| Variant | Model | Dims | Max tokens | Size | Why it is in the comparison |
|---|---|---|---|---|---|
| `potion_retrieval_32m` | minishlab/potion-retrieval-32M | 512 | 512 | 0.13 GB | Static embeddings (Model2Vec): no transformer at query time, extremely fast; tests how much quality speed costs |
| `minilm_l6` | sentence-transformers/all-MiniLM-L6-v2 | 384 | 256 | 0.09 GB | The classic default in tutorials; short context truncates long clauses |
| `bge_small` (baseline) | BAAI/bge-small-en-v1.5 | 384 | 512 | 0.07 GB | Used in experiment 1; strong small retrieval model |
| `bge_base` | BAAI/bge-base-en-v1.5 | 768 | 512 | 0.21 GB | Same family, 3x larger: is size worth it? |
| `arctic_m` | snowflake/snowflake-arctic-embed-m | 768 | 512 | 0.43 GB | Retrieval-tuned; needs a query instruction prefix |
| `granite_small_r2` | ibm-granite/granite-embedding-small-english-r2 | 384 | 8,192 | 0.18 GB | Recent ModernBERT-based model, long context, permissive licence |
| `nomic_v15` | nomic-ai/nomic-embed-text-v1.5 | 768 | 8,192 | 0.52 GB | Long context; needs `search_query:` / `search_document:` prefixes |
| `nomic_v15_no_prefix` | same, prefixes removed | 768 | 8,192 | 0.52 GB | Ablation: measures what the training prefixes are worth |

**Instruction prefixes.** Some models were trained with a fixed text in front of queries
and/or documents. FastEmbed does not add them, so the embedder adds them from
[`presets.py`](../../src/third_umpire/rag/embedding/presets.py). Leaving them out quietly
lowers scores and would make the comparison unfair; the ablation variant measures by how much.

**Length-sorted batches.** Texts are sorted by length before embedding (and restored to
their order afterwards), so each batch pads to a similar length. Identical vectors, faster indexing.

## What decides the winner

1. MRR@10 and Hit@5. A gap is treated as real only when McNemar p < 0.05.
2. If quality ties: the smaller model (cheaper hosting, faster queries, less vector storage).

## Results

Generated: [results/embedding-models.md](results/embedding-models.md) · MLflow experiment `embedding-models`.

## Findings

_Pending the run on the user's laptop._
