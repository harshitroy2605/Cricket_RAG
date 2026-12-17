"""Check the judge against human grading.

    uv run python scripts/grading.py make --tag pilot2 --n 30
    (open eval/answers/pilot2_grading.csv in Excel, fill the two "human_" columns, save as CSV)
    uv run python scripts/grading.py score --tag pilot2

`make` writes a sheet of judged answers, balanced across question sets and judge verdicts.
The judge's own verdicts are not in the sheet, so the grader is not influenced by them.
`score` reports how often the judge agrees with the human, Cohen's kappa (agreement
beyond chance: above 0.6 is usually taken as substantial), and every disagreement.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.judge import JUDGE_PROMPT_VERSION, cited_sources_text

OUT = PROJECT_ROOT / "eval" / "answers"
LABELS = ("correct", "partial", "incorrect")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 3)


def make(tag: str, n: int, seed: int) -> None:
    answers = {r["id"]: r for r in read_jsonl(OUT / f"{tag}.jsonl")}
    judged = [
        j
        for j in read_jsonl(OUT / f"{tag}.{JUDGE_PROMPT_VERSION}.judged.jsonl")
        if j["judged_by"] != "rule"
    ]
    groups: dict[tuple, list] = {}
    for j in judged:
        groups.setdefault((j["set"], j["correctness"]), []).append(j)
    rng, picked = random.Random(seed), []
    while len(picked) < min(n, len(judged)):  # round-robin over groups keeps the sample balanced
        for g in sorted(groups):
            if groups[g] and len(picked) < n:
                picked.append(groups[g].pop(rng.randrange(len(groups[g]))))
    path = OUT / f"{tag}_grading.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel reads UTF-8
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "question",
                "reference",
                "answer",
                "cited_sources",
                "human_correctness (correct/partial/incorrect)",
                "human_all_claims_supported (yes/no)",
                "notes",
            ]
        )
        for j in picked:
            r = answers[j["id"]]
            w.writerow(
                [
                    r["id"],
                    r["question"],
                    r.get("evidence") or "none (out of scope)",
                    r["answer"],
                    cited_sources_text(r),
                    "",
                    "",
                    "",
                ]
            )
    print(f"Wrote {len(picked)} answers to {path}")


def score(tag: str) -> None:
    judged = {j["id"]: j for j in read_jsonl(OUT / f"{tag}.{JUDGE_PROMPT_VERSION}.judged.jsonl")}
    with open(OUT / f"{tag}_grading.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f)][1:]
    human_c, judge_c, human_f, judge_f, diffs = [], [], [], [], []
    for r in rows:
        qid, hc, hf = r[0], r[5].strip().lower(), r[6].strip().lower()
        if hc not in LABELS or hf not in ("yes", "no"):
            continue
        j = judged[qid]
        jf = "yes" if j["faithfulness"] == 1.0 else "no"
        human_c.append(hc), judge_c.append(j["correctness"])
        human_f.append(hf), judge_f.append(jf)
        if hc != j["correctness"] or hf != jf:
            diffs.append((qid, hc, j["correctness"], hf, jf, j["reason"]))
    n = len(human_c)
    if n == 0:
        raise SystemExit("no graded rows: fill the two human_ columns first")
    agree_c = sum(a == b for a, b in zip(human_c, judge_c, strict=True)) / n
    agree_f = sum(a == b for a, b in zip(human_f, judge_f, strict=True)) / n
    result = {
        "graded": n,
        "correctness_agreement": round(agree_c, 3),
        "correctness_kappa": cohen_kappa(human_c, judge_c),
        "faithfulness_agreement": round(agree_f, 3),
        "faithfulness_kappa": cohen_kappa(human_f, judge_f),
    }
    (OUT / f"{tag}_grading_result.{JUDGE_PROMPT_VERSION}.json").write_text(
        json.dumps({**result, "disagreements": diffs}, indent=2)
    )
    print(json.dumps(result, indent=2))
    for d in diffs:
        print(f"  {d[0]}: human {d[1]}/{d[3]}, judge {d[2]}/{d[4]} - judge said: {d[5]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "score"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    make(a.tag, a.n, a.seed) if a.action == "make" else score(a.tag)


if __name__ == "__main__":
    main()
