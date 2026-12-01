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

1. Among models whose MRR beats the baseline with `perm_p_mrr` < 0.05 (paired permutation
   test on reciprocal rank), the one with the highest MRR.
2. If none qualifies: the baseline `bge_small` (smallest, fastest; cheapest to host).

The first run tested only hit@5 (McNemar). Hit@5 turned out saturated (0.86–0.91 for six
models), so the rule above was fixed before the MRR and hit@1 tests were computed (P4-5).

## Results

Generated: [results/embedding-models.md](results/embedding-models.md) · MLflow experiment `embedding-models`.

## Findings

Run on the user's laptop, 16 November 2026 (CPU, FastEmbed, Qdrant server). Index times are
from the first run; the second run reused every index and added the MRR and hit@1 tests.

| Model | Hit@1 | Hit@5 | MRR@10 | perm p (MRR) | Hit@1 win/loss vs baseline | Index time | Query p50 |
|---|---|---|---|---|---|---|---|
| **arctic_m** | **0.76** | 0.90 | **0.83** | **0.006** | **14 / 4 (p 0.03)** | 305 s | 29 ms |
| bge_base | 0.67 | 0.91 | 0.77 | 0.17 | 9 / 5 | 294 s | 24 ms |
| nomic_v15 | 0.61 | 0.90 | 0.73 | 0.61 | 6 / 6 | 473 s | 33 ms |
| bge_small (baseline) | 0.61 | 0.87 | 0.72 | – | – | 97 s | 14 ms |
| nomic_v15_no_prefix | 0.59 | 0.89 | 0.71 | 0.78 | 6 / 8 | 413 s | 30 ms |
| granite_small_r2 | 0.60 | 0.86 | 0.69 | 0.47 | 6 / 7 | 151 s | 16 ms |
| minilm_l6 | 0.57 | 0.83 | 0.69 | 0.47 | 7 / 10 | 47 s | 11 ms |
| potion_retrieval_32m | 0.43 | 0.71 | 0.55 | 0.001 (worse) | 6 / 19 | 21 s | 8 ms |

- **Winner: `arctic_m`.** It is the only model whose ranking gain over the baseline is
  unlikely to be noise. It moves the correct rule to rank 1 on 14 questions and loses
  it on 4. A model trained specifically for retrieval, with a query instruction, pays off.
- **Getting the answer into the top 5 barely separates the models.** Six models land
  between 0.86 and 0.91 Hit@5 with no significant differences. They differ in *ranking*,
  which matters for citations, for a re-ranker's starting point, and for LLMs that weight
  the first passages most.
- **Bigger is not automatically better.** BGE-base (3x BGE-small) gains 0.05 MRR, not
  significant. Long-context models (Granite, Nomic, 8k tokens) bring nothing, because
  clause chunks are already short.
- **Prefixes matter, modestly.** Nomic with its trained prefixes vs without: MRR 0.73 vs
  0.71, Hit@1 0.61 vs 0.59. Same direction as the model card; too small to test here.
- **Static embeddings are significantly worse** (potion: 11 top-5 losses, 0 wins,
  p 0.001), despite indexing 4.5x faster. Speed is not worth that here.
- **Method lesson:** the first run tested only hit@5, which is saturated, and would have
  defaulted to BGE-small. The primary test now runs on MRR (decision P4-5, fixed before
  those p-values were computed).

**Cost of the choice (measured by `scripts/profile_embedders.py`):** Arctic adds 434 MB of
memory once loaded (BGE-small: 122 MB), takes 18.4 ms to embed a question (5.4 ms) and
embeds 6.5 chunks per second (16.2). Building its index took 305 s (97 s). Whether a specific
free hosting tier fits has not been tested; that is checked in the deployment phase.

**Caveats from the per-question analysis:**
- Arctic beats the baseline significantly, but not BGE-base (MRR p = 0.099). It was chosen
  because it alone passed the pre-set rule.
- With a Bonferroni correction for 7 comparisons (threshold 0.0071), Arctic's MRR gain
  (p = 0.0057) still passes; its Hit@1 gain (p = 0.031) alone would not.
- Two questions defeat all eight models: "When is a six awarded?" (the chunk says
  "boundary 6", never "six") and the five-day Test overs question (both Test documents are
  tagged `test`, so the four-day rule, 98 overs, is retrieved instead of 90).
- MiniLM truncates 404 of 1,859 chunks at 256 tokens; the 512-token models truncate 4.

Full report: [Embedding model experiment report](https://claude.ai/artifact/1NGRwxHfv4HwpKxLTwjm3a).

**Decision:** `snowflake/snowflake-arctic-embed-m` (with its query prefix) is the fixed
embedder for experiments 3 and 4.

**Independent validation (30 Nov 2026):** strengthened. Pooled over 270 questions arctic-embed-m beats bge-small (p 0.0002, passes Bonferroni), bge-base (p 0.002) and Nomic (p 0.001). See [independent-validation.md](independent-validation.md).
