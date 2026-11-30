"""Check an answer key: every evidence phrase must appear verbatim in every listed document.

    # the original set (fails on any problem)
    uv run python scripts/validate_golden.py

    # an externally written set: check, repair what is safe, write the clean file
    uv run python scripts/validate_golden.py eval/golden/raw/chatgpt.jsonl \
        --prefix chatgpt --out eval/golden/rules_ext_chatgpt.jsonl

A wrong answer key silently corrupts every metric computed from it, so this runs
before any experiment on a new question set.
"""

import argparse
import statistics
import sys
from pathlib import Path

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.golden_check import check_set, evidence_overlap
from third_umpire.rag.loading import RulesPDFLoader, plain_text
from third_umpire.sources import enabled_documents

ORIGINAL = PROJECT_ROOT / "eval" / "golden" / "rules_v1.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", type=Path, default=ORIGINAL)
    ap.add_argument("--prefix", default="", help="prepended to every id, e.g. chatgpt")
    ap.add_argument("--out", type=Path, help="write the kept (and repaired) questions here")
    args = ap.parse_args()

    docs = enabled_documents()
    texts = {d.id: plain_text(RulesPDFLoader(d).load()[0]) for d in docs}
    formats = {d.id: list(d.formats) for d in docs}
    res = check_set(args.input.read_text(encoding="utf-8-sig"), texts, formats, args.prefix)

    kept = res.kept
    kinds = {k: sum(q.kind == k for q in kept) for k in ("general", "format_specific")}
    fmts = {f: sum(q.format == f for q in kept) for f in ("test", "odi", "t20i")}
    total = len(kept) + len(res.rejected)
    print(
        f"{args.input.name}: {total} lines -> kept {len(kept)}, rejected {len(res.rejected)}, "
        f"repaired {len({r.split(':')[0] for r in res.repaired} & {q.id for q in kept})}"
    )
    print(f"kept: {kinds} | {fmts}")
    if kept:
        overlap = [evidence_overlap(q.question, q.evidence) for q in kept]
        print(
            f"question/evidence word overlap: median {statistics.median(overlap):.0%} "
            "(lower = more paraphrased)"
        )
    for title, items in (
        ("REJECTED", res.rejected),
        ("REPAIRED", res.repaired),
        ("WARNING", res.warnings),
    ):
        for item in items:
            print(f"  {title} {item}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(q.model_dump_json() + "\n" for q in kept), encoding="utf-8")
        print(f"\nwrote {len(kept)} questions to {args.out}")
        sys.exit(0 if kept else 1)
    sys.exit(1 if (res.rejected or res.repaired) else 0)


if __name__ == "__main__":
    main()
