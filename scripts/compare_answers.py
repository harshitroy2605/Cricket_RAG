"""Compare two answer runs question by question, using their judge verdicts.

    uv run python scripts/compare_answers.py --a pilot2 --b pilot2-v2

Both runs must have been judged with the same judge version. Reports, for each run, the
share of answers judged correct / partial / incorrect, faithfulness and tokens per answer,
then the questions where only one run is correct and an exact McNemar test on them
(the same paired test used in the retrieval experiments).
"""

from __future__ import annotations

import argparse
import json

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.judge import JUDGE_PROMPT_VERSION
from third_umpire.rag.evaluation.stats import mcnemar_exact

OUT = PROJECT_ROOT / "eval" / "answers"


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def describe(tag: str, judged: dict, answers: dict) -> dict:
    rows = [j for j in judged.values() if j["kind"] != "unanswerable"]
    n = len(rows)
    faith = [j["faithfulness"] for j in judged.values() if j["faithfulness"] is not None]
    tokens = [a.get("total_tokens") or 0 for a in answers.values()]
    return {
        "run": tag,
        "answerable": n,
        **{
            lab: round(sum(j["correctness"] == lab for j in rows) / n, 3)
            for lab in ("correct", "partial", "incorrect")
        },
        "faithfulness_mean": round(sum(faith) / len(faith), 3) if faith else None,
        "unanswerable_handled": sum(
            j["correctness"] == "correct" for j in judged.values() if j["kind"] == "unanswerable"
        ),
        "tokens_per_answer": round(sum(tokens) / len(tokens), 1) if tokens else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline run tag")
    ap.add_argument("--b", required=True, help="candidate run tag")
    args = ap.parse_args()
    runs = {}
    for tag in (args.a, args.b):
        judged = {
            j["id"]: j for j in read_jsonl(OUT / f"{tag}.{JUDGE_PROMPT_VERSION}.judged.jsonl")
        }
        answers = {a["id"]: a for a in read_jsonl(OUT / f"{tag}.jsonl")}
        runs[tag] = (judged, answers)
        print(json.dumps(describe(tag, judged, answers)))
    ja, jb = runs[args.a][0], runs[args.b][0]
    shared = sorted(set(ja) & set(jb))
    wins = [q for q in shared if jb[q]["correctness"] == "correct" != ja[q]["correctness"]]
    losses = [q for q in shared if ja[q]["correctness"] == "correct" != jb[q]["correctness"]]
    _, _, p = mcnemar_exact(
        [jb[q]["correctness"] == "correct" for q in shared],
        [ja[q]["correctness"] == "correct" for q in shared],
    )
    print(
        f"\n{len(shared)} shared questions; {args.b} correct where {args.a} was not: "
        f"{len(wins)}; the reverse: {len(losses)}; exact McNemar p = {p:.3f}"
    )
    for q in wins:
        print(f"  + {q}: {ja[q]['correctness']} -> correct ({ja[q].get('missing_conditions')})")
    for q in losses:
        print(f"  - {q}: correct -> {jb[q]['correctness']} ({jb[q].get('reason')})")


if __name__ == "__main__":
    main()
