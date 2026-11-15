"""Check the answer key: every evidence phrase must appear verbatim in every accepted document.

    uv run python scripts/validate_golden.py

A wrong answer key silently corrupts every metric computed from it, so this runs
before any experiment (and whenever questions are added).
"""

import sys

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.golden import load_golden
from third_umpire.rag.evaluation.matching import evidence_coverage
from third_umpire.rag.loading import RulesPDFLoader, plain_text
from third_umpire.sources import enabled_documents

GOLDEN = PROJECT_ROOT / "eval" / "golden" / "rules_v1.jsonl"


def main() -> None:
    texts = {d.id: plain_text(RulesPDFLoader(d).load()[0]) for d in enabled_documents()}
    questions = load_golden(GOLDEN)
    problems = []
    for q in questions:
        for doc_id in q.doc_ids:
            if doc_id not in texts:
                problems.append(f"{q.id}: unknown or disabled document {doc_id}")
            elif (cov := evidence_coverage(q.evidence, texts[doc_id])) < 1.0:
                problems.append(f"{q.id}: evidence only {cov:.0%} found in {doc_id}")
    ids = [q.id for q in questions]
    problems += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]

    kinds = {k: sum(q.kind == k for q in questions) for k in ("general", "format_specific")}
    formats = {f: sum(q.format == f for q in questions) for f in ("test", "odi", "t20i")}
    print(f"{len(questions)} questions | {kinds} | {formats}")
    for p in problems:
        print("  PROBLEM", p)
    print("OK: every evidence phrase found in its documents" if not problems else "")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
