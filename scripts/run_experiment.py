"""Run any RAG component experiment and log every variant to MLflow.

    docker compose up -d qdrant
    uv run python scripts/run_experiment.py experiments/embedding.yml
    uv run python scripts/run_experiment.py experiments/retrieval.yml --only dense,hybrid_rrf
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

Each variant becomes one MLflow run (params = the full pipeline, metrics, per-question
table). A summary sorted by MRR, with 95% intervals and a paired significance test
against the baseline, is written to eval/results/<experiment>.csv and
docs/experiments/results/<experiment>.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlflow

from third_umpire.config import PROJECT_ROOT, get_settings
from third_umpire.rag.evaluation.experiment import (
    Factories,
    compare_to_baseline,
    load_config,
    run_variant,
    sparse_needed,
)
from third_umpire.rag.evaluation.golden import load_golden_sets
from third_umpire.rag.evaluation.tracking import start_experiment
from third_umpire.rag.indexing import get_client
from third_umpire.sources import enabled_documents

COLUMNS = [
    "variant",
    "hit_at_1",
    "hit_at_5",
    "hit_at_5_ci",
    "mrr_at_10",
    "perm_p_mrr",
    "hit1_win_loss",
    "mcnemar_p_hit1",
    "hit5_win_loss",
    "mcnemar_p",
    "ndcg_at_5",
    "hit_at_5_general",
    "hit_at_5_format_specific",
    "context_chars_at_k_mean",
    "indexing_seconds",
    "retrieve_ms_p50",
    "rerank_ms_p50",
]
STAT_KEYS = (
    "wins_vs_baseline",
    "losses_vs_baseline",
    "mcnemar_p",
    "hit1_wins_vs_baseline",
    "hit1_losses_vs_baseline",
    "mcnemar_p_hit1",
    "perm_p_mrr",
)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def token_counter(model: str):
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(model)
        tok.no_truncation()  # count the full text, not the tokenizer's built-in cap
        tok.no_padding()  # some tokenizer files pad every text to a fixed length
        return lambda text: len(tok.encode(text).ids)
    except Exception:  # noqa: BLE001 - not every model publishes a tokenizer.json
        return None


def flatten(prefix: str, d: dict) -> dict:
    return {
        f"{prefix}.{k}": json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in d.items()
    }


def log_artifacts(res) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "per_question.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res.per_question[0]))
            w.writeheader()
            w.writerows(res.per_question)
        with open(tmp / "sample_chunks.jsonl", "w", encoding="utf-8") as f:
            for c in res.chunks[:: max(1, len(res.chunks) // 40)]:
                meta = {k: v for k, v in c.metadata.items() if k != "parent_text"}
                f.write(json.dumps({"text": c.page_content, "metadata": meta}, default=str) + "\n")
        mlflow.log_artifacts(str(tmp))


def write_summary(results, cfg, config_path: Path, golden_label: str, n_questions: int) -> None:
    rows = []
    for r in sorted(results, key=lambda r: -r.metrics["mrr_at_10"]):
        m = r.metrics
        rows.append(
            {
                "variant": r.variant + (" (baseline)" if r.variant == cfg.baseline else ""),
                **m,
                "hit_at_5_ci": f"{m['hit_at_5_ci_low']}-{m['hit_at_5_ci_high']}",
                "hit1_win_loss": f"{m['hit1_wins_vs_baseline']}/{m['hit1_losses_vs_baseline']}",
                "hit5_win_loss": f"{m['wins_vs_baseline']}/{m['losses_vs_baseline']}",
            }
        )
    out_csv = PROJECT_ROOT / "eval" / "results" / f"{cfg.experiment}.csv"
    out_md = PROJECT_ROOT / "docs" / "experiments" / "results" / f"{cfg.experiment}.md"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    out_pq = PROJECT_ROOT / "eval" / "results" / f"{cfg.experiment}_per_question.csv"
    pq_rows = [{"variant": r.variant, **q} for r in results for q in r.per_question]
    with open(out_pq, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pq_rows[0]))
        w.writeheader()
        w.writerows(pq_rows)
    cols = [c for c in COLUMNS if any(c in r for r in rows)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    out_md.write_text(
        f"# Results: {cfg.experiment}\n\nComponent under test: **{cfg.component}**. "
        f"Generated by `scripts/run_experiment.py` from `experiments/{config_path.name}` "
        f"on question set `{golden_label}` ({n_questions} questions); sorted by MRR@10.\n\n"
        "Paired tests against the baseline (same questions; p < 0.05 = unlikely to be "
        "noise): `perm_p_mrr` = permutation test on reciprocal rank (primary); "
        "`hit1_win_loss` / `hit5_win_loss` = questions only this variant / only the baseline "
        "got at rank 1 / in the top 5, tested with exact McNemar (`mcnemar_p_hit1`, "
        "`mcnemar_p`). `hit_at_5_ci` = 95% Wilson interval.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print("\n" + "\n".join(lines))
    for path in (out_csv, out_pq, out_md):
        print(f"Saved {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path, help="experiments/<name>.yml")
    ap.add_argument("--only", help="comma-separated variant names (baseline is always added)")
    ap.add_argument(
        "--golden",
        nargs="+",
        type=Path,
        help="question file(s) to use instead of the config's golden_set",
    )
    ap.add_argument(
        "--tag",
        help="suffix for the experiment name and result files "
        "(default: the question file names when --golden is used)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    golden_paths = args.golden or [PROJECT_ROOT / cfg.golden_set]
    golden_label = "+".join(p.stem for p in golden_paths)
    tag = args.tag or (golden_label if args.golden else "")
    if tag:  # separate MLflow experiment and result files; originals are never overwritten
        cfg = cfg.model_copy(update={"experiment": f"{cfg.experiment}__{tag}"})
    names = list(cfg.variants)
    if args.only:
        names = list(dict.fromkeys([cfg.baseline, *args.only.split(",")]))
    try:
        client = get_client()
        client.get_collections()
    except Exception:  # noqa: BLE001
        sys.exit(
            f"Qdrant not reachable at {get_settings().qdrant_url}. "
            "Start it: docker compose up -d qdrant"
        )

    documents = enabled_documents()
    questions = load_golden_sets(golden_paths)
    need = sparse_needed(cfg)
    start_experiment(cfg.experiment)
    print(
        f"{cfg.experiment}: {len(names)} variants, {len(documents)} documents, "
        f"{len(questions)} questions\n"
    )

    results, counters = [], {}
    for name in names:
        p = cfg.pipeline(name)
        model = p.embedder["model"]
        counters.setdefault(model, token_counter(model))
        print(f"== {name} ...", flush=True)
        with mlflow.start_run(run_name=name):  # wraps the work, so duration is real
            mlflow.set_tags(
                {
                    "component": cfg.component,
                    "variant": name,
                    "baseline": cfg.baseline,
                    "git_commit": git_commit(),
                    "golden_set": golden_label,
                }
            )
            mlflow.log_params(
                {
                    "k": cfg.k,
                    "search_k": cfg.search_k,
                    "relevance_threshold": cfg.relevance_threshold,
                    "candidates": p.candidates,
                    **{
                        k: v
                        for c in ("chunker", "embedder", "retriever", "reranker")
                        for k, v in flatten(c, getattr(p, c)).items()
                    },
                }
            )
            res = run_variant(
                name,
                cfg,
                documents,
                questions,
                client,
                Factories(token_counter=counters[model]),
                sparse_for_index=need[repr((p.chunker, p.embedder))],
            )
            mlflow.log_metrics(res.metrics)
            mlflow.set_tag("collection", res.collection)
            log_artifacts(res)
            res.run_id = mlflow.active_run().info.run_id
        m = res.metrics
        print(
            f"   hit@5 {m['hit_at_5']}  MRR {m['mrr_at_10']}  index {m['indexing_seconds']}s"
            f"{' (reused)' if m['index_reused'] else ''}  retrieve p50 {m['retrieve_ms_p50']}ms"
            f"  rerank p50 {m['rerank_ms_p50']}ms"
        )
        results.append(res)

    compare_to_baseline(results, cfg)
    for r in results:  # paired stats need every variant, so they are logged afterwards
        with mlflow.start_run(run_id=r.run_id):
            mlflow.log_metrics({k: r.metrics[k] for k in STAT_KEYS})
    write_summary(results, cfg, args.config, golden_label, len(questions))
    print("\nBrowse runs: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
