"""Retrieval as real users get it: format read from the question, with and without
merging identical clauses across rule books. Uses no LLM requests.

    uv run python scripts/check_retrieval.py

For every golden question: detect the format (and Test variant) from the text, retrieve
the 5 sources exactly as the answer step does, and record whether one of them holds the
evidence (a source from any book counts when the question names no format, as in the
answer scoring). Results by split (pilot / dev / test) and by whether a format was
detected, plus an exact McNemar test on the dev split. Per-question results:
eval/results/retrieval-detected_per_question.csv
"""

import csv

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.golden import load_golden
from third_umpire.rag.evaluation.matching import evidence_coverage
from third_umpire.rag.evaluation.splits import load_splits
from third_umpire.rag.evaluation.stats import mcnemar_exact
from third_umpire.rag.generation import RulesQA
from third_umpire.rag.generation.context import clause_text
from third_umpire.rag.retrieval import detect_format, detect_test_variant

GOLDEN = PROJECT_ROOT / "eval" / "golden"
FILES = {
    "original": "rules_v1.jsonl",
    "chatgpt": "rules_ext_chatgpt.jsonl",
    "gemini": "rules_ext_gemini.jsonl",
}


def hit(q, fmt, docs) -> int | None:
    """Rank (1-5) of the first source holding the evidence, or None."""
    for i, d in enumerate(docs, 1):
        ok_doc = fmt is None or d.metadata["doc_id"] in q.doc_ids
        if ok_doc and evidence_coverage(q.evidence, d.page_content) >= 0.8:
            return i
    return None


def main() -> None:
    qa = RulesQA.from_config(llm=object())
    splits = load_splits(GOLDEN / "splits.json")
    split_of = {i: name for name, ids in splits.items() for i in ids}
    rows = []
    for qset, fname in FILES.items():
        for q in load_golden(GOLDEN / fname):
            fmt = detect_format(q.question)
            variant = detect_test_variant(q.question) if fmt in (None, "test") else None
            row = {
                "id": q.id,
                "set": qset,
                "split": split_of.get(q.id, "?"),
                "format_named": fmt is not None,
            }
            for dedupe in (False, True):
                qa.dedupe = dedupe
                docs = qa.retrieve(q.question, fmt, variant)
                rank = hit(q, fmt, docs)
                tag = "dedupe" if dedupe else "plain"
                row[f"{tag}_rank"] = rank or ""
                row[f"{tag}_distinct"] = len({clause_text(d) for d in docs})
            rows.append(row)
    out = PROJECT_ROOT / "eval" / "results" / "retrieval-detected_per_question.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'split':6} {'format named':13} {'n':>4} {'hit@5 plain':>12} {'hit@5 dedupe':>13}")
    for split in ("pilot", "dev", "test"):
        for named in (True, False, None):
            sel = [
                r
                for r in rows
                if r["split"] == split and (named is None or r["format_named"] == named)
            ]
            if not sel:
                continue
            a = sum(bool(r["plain_rank"]) for r in sel)
            b = sum(bool(r["dedupe_rank"]) for r in sel)
            label = {True: "yes", False: "no", None: "all"}[named]
            n = len(sel)
            print(f"{split:6} {label:13} {n:>4} {a:>5} ({a / n:.3f}) {b:>6} ({b / n:.3f})")
    dev = [r for r in rows if r["split"] == "dev"]
    w_, l_, p = mcnemar_exact(
        [bool(r["dedupe_rank"]) for r in dev], [bool(r["plain_rank"]) for r in dev]
    )
    print(
        f"\ndev: dedupe finds the rule where plain does not: {w_}; the reverse: {l_}; "
        f"exact McNemar p = {p:.3f}"
    )
    print(
        f"distinct passages among the 5 sources (mean, all questions): plain "
        f"{sum(r['plain_distinct'] for r in rows) / len(rows):.2f}, dedupe "
        f"{sum(r['dedupe_distinct'] for r in rows) / len(rows):.2f}"
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
