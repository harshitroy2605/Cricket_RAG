"""Measure what each embedding model costs to run: memory, load time, speed.

Retrieval quality comes from run_experiment.py; this answers the deployment questions
(will it fit a small container? how long is a cold start?). Each model is measured in
its own fresh Python process, so memory numbers are not polluted by earlier models.

    uv run python scripts/profile_embedders.py experiments/embedding.yml

Per model:
- load_seconds         : model construction from the local cache (cold-start cost)
- rss_after_load_mb    : process memory after loading
- peak_rss_mb          : peak process memory during load + embedding
- docs_per_second      : embedding throughput on a fixed sample of clause chunks
- query_ms_p50 / p95   : time to embed one golden question (model only, no Qdrant)
- max_tokens_applied   : the truncation limit FastEmbed actually applies to this model
- chunk_tokens_*       : full (untruncated) length of every clause chunk, counted with the
                         model's own FastEmbed tokenizer, document prefix included
- chunks_truncated     : chunks longer than max_tokens_applied (text the model never sees)
Output: eval/results/<experiment>_profile.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import psutil

from third_umpire.config import PROJECT_ROOT

SAMPLE_CHUNKS = 300


def peak_rss_mb() -> float:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:  # Linux / macOS
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = kb if sys.platform == "darwin" else kb * 1024
    return round(peak / 2**20, 1)


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / 2**20, 1)


def child(spec_json: str) -> None:
    """Runs in a fresh process: measure one embedding model."""
    from third_umpire.rag.chunking import get_chunker
    from third_umpire.rag.embedding import get_embedder
    from third_umpire.rag.evaluation.experiment import load_config
    from third_umpire.rag.evaluation.golden import load_golden
    from third_umpire.sources import enabled_documents

    args = json.loads(spec_json)
    cfg = load_config(PROJECT_ROOT / args["config"])
    p = cfg.pipeline(args["variant"])
    chunker = get_chunker(p.chunker["name"], **p.params("chunker"))
    chunks = [c.page_content for d in enabled_documents() for c in chunker.chunk(d)]
    sample = chunks[:: max(1, len(chunks) // SAMPLE_CHUNKS)][:SAMPLE_CHUNKS]
    questions = [q.question for q in load_golden(PROJECT_ROOT / cfg.golden_set)]

    spec = dict(p.embedder)
    embedder = get_embedder(spec.pop("model"), **spec)
    rss_before = rss_mb()
    t0 = time.perf_counter()
    embedder._model  # noqa: B018 - triggers the (lazy) model load
    load_s = time.perf_counter() - t0
    rss_loaded = rss_mb()

    embedder.embed_query("warm-up")  # first call initialises ONNX Runtime buffers

    from tokenizers import Tokenizer

    model_tokenizer = embedder._model.model.tokenizer  # what FastEmbed really uses
    applied = (model_tokenizer.truncation or {}).get("max_length")
    full = Tokenizer.from_str(model_tokenizer.to_str())
    full.no_truncation()
    full.no_padding()
    tokens = sorted(
        len(e.ids) for e in full.encode_batch([embedder.document_prefix + c for c in chunks])
    )
    t0 = time.perf_counter()
    embedder.embed_documents(sample)
    docs_per_s = len(sample) / (time.perf_counter() - t0)

    lat = []
    for q in questions:
        t0 = time.perf_counter()
        embedder.embed_query(q)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    print(
        json.dumps(
            {
                "variant": args["variant"],
                "model": p.embedder["model"],
                "load_seconds": round(load_s, 2),
                "rss_before_load_mb": rss_before,
                "rss_after_load_mb": rss_loaded,
                "model_rss_mb": round(rss_loaded - rss_before, 1),
                "peak_rss_mb": peak_rss_mb(),
                "docs_per_second": round(docs_per_s, 1),
                "sample_chunks": len(sample),
                "query_ms_p50": round(statistics.median(lat), 1),
                "query_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1),
                "max_tokens_applied": applied,
                "n_chunks": len(tokens),
                "chunk_tokens_median": statistics.median(tokens),
                "chunk_tokens_max": tokens[-1],
                "chunks_truncated": sum(t > applied for t in tokens) if applied else 0,
            }
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        child(args.child)
        return

    from third_umpire.rag.evaluation.experiment import load_config

    cfg = load_config(PROJECT_ROOT / args.config)
    machine = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
    }
    print(f"machine: {machine}\n")
    rows = []
    for variant in cfg.variants:
        print(f"== {variant} ...", flush=True)
        out = subprocess.run(
            [
                sys.executable,
                __file__,
                args.config,
                "--child",
                json.dumps({"config": args.config, "variant": variant}),
            ],
            capture_output=True,
            text=True,
        )
        if out.returncode != 0:
            print(out.stderr[-1500:])
            continue
        row = json.loads(out.stdout.strip().splitlines()[-1]) | machine
        print(
            f"   load {row['load_seconds']}s  model RAM {row['model_rss_mb']} MB  "
            f"peak {row['peak_rss_mb']} MB  {row['docs_per_second']} chunks/s  "
            f"query p50 {row['query_ms_p50']} ms  limit {row['max_tokens_applied']} tokens, "
            f"{row['chunks_truncated']}/{row['n_chunks']} chunks truncated"
        )
        rows.append(row)

    out_csv = PROJECT_ROOT / "eval" / "results" / f"{cfg.experiment}_profile.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out_csv.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
