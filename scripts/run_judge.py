"""Judge stored answers for correctness and faithfulness.

    uv run python scripts/run_judge.py --tag pilot2

Reads eval/answers/<tag>.jsonl (from run_answers.py) and appends one verdict per answer
to eval/answers/<tag>.<judge version>.judged.jsonl. Like the answer runner it resumes
after a stop, is paced under the judge model's per-minute limits, stops cleanly on a
daily limit, and never judges the same prompt twice (eval/answers/judge_cache.jsonl).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from third_umpire.config import PROJECT_ROOT, get_settings
from third_umpire.rag.evaluation.answers import RateLimiter, daily_limit, retry_after
from third_umpire.rag.evaluation.judge import (
    JUDGE_PROMPT_VERSION,
    Judge,
    get_judge_llm,
    summarise_judged,
)

OUT = PROJECT_ROOT / "eval" / "answers"
CACHE = OUT / "judge_cache.jsonl"


def read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="answers file eval/answers/<tag>.jsonl")
    ap.add_argument("--rpm", type=int, default=30)
    ap.add_argument("--tpm", type=int, default=8000)
    args = ap.parse_args()

    answers = read_jsonl(OUT / f"{args.tag}.jsonl")
    if not answers:
        raise SystemExit(f"no answers in eval/answers/{args.tag}.jsonl")
    out = OUT / f"{args.tag}.{JUDGE_PROMPT_VERSION}.judged.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    cache = {e["key"]: e["value"] for e in read_jsonl(CACHE)}
    model = get_settings().judge_model
    judge, limiter = Judge(get_judge_llm(model), model), RateLimiter(args.rpm, args.tpm)
    todo = [r for r in answers if r["id"] not in done]
    print(f"{args.tag}: {len(todo)} answers to judge ({len(done)} done); judge {model}")

    for i, row in enumerate(todo, 1):
        for attempt in range(6):
            if not row["abstained"]:
                limiter.wait()
            try:
                v = judge.judge(row, cache)
                break
            except Exception as e:
                msg = str(e)
                if daily_limit(msg):
                    print(f"\nDaily limit reached: {msg[:200]}\nRun the same command later.")
                    return finish(out, args.tag, model)
                wait = retry_after(msg) if ("429" in msg or "rate limit" in msg.lower()) else None
                if wait is None or attempt == 5:
                    raise
                print(f"   rate limited, waiting {wait + 1:.0f}s")
                time.sleep(wait + 1)
        if v["judged_by"] != "rule" and not v["cached"]:
            append(
                CACHE,
                {
                    "key": v["judge_key"],
                    "value": {k: x for k, x in v.items() if k not in ("cached", "judge_key")},
                },
            )
            limiter.record(v["usage"].get("total_tokens", 0))
        append(out, {"id": row["id"], "set": row["set"], "kind": row["kind"], **v})
        faith = "-" if v["faithfulness"] is None else f"{v['faithfulness']:.2f}"
        print(
            f"[{i}/{len(todo)}] {row['set']}:{row['id']} {v['correctness']}, "
            f"faithfulness {faith}" + (" (cached)" if v["cached"] else "")
        )
    finish(out, args.tag, model)


def finish(out, tag: str, model: str) -> None:
    rows = read_jsonl(out)
    summary = summarise_judged(rows)
    by_set = {
        s: summarise_judged([r for r in rows if r["set"] == s])
        for s in sorted({r["set"] for r in rows})
    }
    (OUT / f"{tag}_judge_summary.json").write_text(
        json.dumps(
            {"overall": summary, "by_set": by_set, "judge": model, "prompt": JUDGE_PROMPT_VERSION},
            indent=2,
        )
    )
    print("\n" + json.dumps(summary, indent=2))
    unsupported = [r for r in rows if r["faithfulness"] is not None and r["faithfulness"] < 1]
    for r in unsupported:
        bad = [c["text"] for c in r["claims"] if not c["supported"]]
        print(f"  unsupported in {r['id']}: {bad}")

    import mlflow

    from third_umpire.rag.evaluation.tracking import start_experiment

    start_experiment("answer-evaluation")
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJECT_ROOT
    ).stdout.strip()
    with mlflow.start_run(run_name=f"{tag}-judge"):
        mlflow.set_tags({"git_commit": commit, "judge": model, "prompt": JUDGE_PROMPT_VERSION})
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        for s, v in by_set.items():
            mlflow.log_metrics({f"{s}.{k}": x for k, x in v.items() if isinstance(x, (int, float))})
        mlflow.log_artifact(str(out))
    print(f"\nSaved {out}; MLflow run '{tag}-judge'")


if __name__ == "__main__":
    main()
