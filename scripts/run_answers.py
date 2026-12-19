"""Generate and score answers for golden (and unanswerable) questions.

    docker compose up -d qdrant
    uv run python scripts/run_answers.py --tag pilot --limit 10
    uv run python scripts/run_answers.py --tag baseline \
        --golden eval/golden/rules_v1.jsonl eval/golden/rules_ext_chatgpt.jsonl \
                 eval/golden/rules_ext_gemini.jsonl \
        --unanswerable eval/golden/rules_unanswerable_v1.jsonl

Every answer is appended to eval/answers/<tag>.jsonl as soon as it exists, so a run that
stops (a daily limit, a closed laptop) resumes where it left off when started again with
the same tag. Identical prompts are never sent twice: eval/answers/llm_cache.jsonl is
shared by all runs. Requests are paced under the per-minute limits (--rpm, --tpm); when
the provider reports a daily limit the run saves and exits, to be resumed later.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from third_umpire.config import PROJECT_ROOT, get_settings
from third_umpire.rag.evaluation.answers import (
    RateLimiter,
    daily_limit,
    retry_after,
    score_answer,
    score_unanswerable,
    summarise,
)
from third_umpire.rag.evaluation.golden import load_golden, load_unanswerable

OUT = PROJECT_ROOT / "eval" / "answers"
CACHE = OUT / "llm_cache.jsonl"


def load_cache() -> dict:
    if not CACHE.exists():
        return {}
    with open(CACHE, encoding="utf-8") as f:
        return {e["key"]: e["value"] for e in map(json.loads, f) if e}


def append(path: Path, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def questions(args) -> list[tuple[str, object, bool]]:
    keep = None
    if args.split != "all":
        from third_umpire.rag.evaluation.splits import load_splits

        keep = load_splits(PROJECT_ROOT / "eval" / "golden" / "splits.json")[args.split]
    items = []
    for p in args.golden:
        name = Path(p).stem.replace("rules_ext_", "").replace("rules_v1", "original")
        qs = load_golden(Path(p))
        qs = [q for q in qs if keep is None or q.id in keep]
        items += [(name, q, False) for q in qs[: args.limit or None]]
    for p in args.unanswerable or []:
        qs = load_unanswerable(Path(p))
        qs = [q for q in qs if keep is None or q.id in keep]
        items += [("unanswerable", q, True) for q in qs[: args.limit or None]]
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="run name; reuse it to resume")
    ap.add_argument("--golden", nargs="+", default=["eval/golden/rules_v1.jsonl"])
    ap.add_argument("--unanswerable", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N questions of each file")
    ap.add_argument(
        "--split",
        choices=["all", "pilot", "dev", "test"],
        default="all",
        help="question split from eval/golden/splits.json",
    )
    ap.add_argument(
        "--format-mode",
        choices=["detected", "gold"],
        default="detected",
        help="detected = read the format from the question, as for real users",
    )
    ap.add_argument(
        "--overrides",
        default="{}",
        help="JSON replacing pipeline.yml keys, e.g. '{\"expand_sections\": true}'",
    )
    ap.add_argument("--rpm", type=int, default=30)
    ap.add_argument("--tpm", type=int, default=8000)
    args = ap.parse_args()

    from third_umpire.rag.generation import RulesQA

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.tag}.jsonl"
    meta = OUT / f"{args.tag}.meta.json"
    overrides = json.loads(args.overrides)
    run_meta = {
        "tag": args.tag,
        "format_mode": args.format_mode,
        "overrides": overrides,
        "golden": args.golden,
        "unanswerable": args.unanswerable,
        "model": get_settings().llm_model,
        "reasoning_effort": get_settings().llm_reasoning_effort,
    }
    if meta.exists() and json.loads(meta.read_text())["overrides"] != overrides:
        sys.exit(f"{meta} was made with different settings; use a new --tag")
    meta.write_text(json.dumps(run_meta, indent=2))

    qa = RulesQA.from_config(overrides=overrides)
    cache, limiter = load_cache(), RateLimiter(args.rpm, args.tpm)
    todo = [(s, q, u) for s, q, u in questions(args) if q.id not in done_ids(out)]
    print(
        f"{args.tag}: {len(todo)} questions to answer ({len(done_ids(out))} already done); "
        f"{len(cache)} cached prompts"
    )

    spent_now = 0
    for i, (qset, q, unans) in enumerate(todo, 1):
        fmt = None if unans or args.format_mode == "detected" else q.format
        for attempt in range(6):
            before = len(cache)
            limiter.wait()
            try:
                ans = qa.ask(q.question, fmt=fmt, cache=cache)
                break
            except Exception as e:  # provider errors arrive as several exception types
                msg = str(e)
                if daily_limit(msg):
                    print(
                        f"\nDaily limit reached after {i - 1} new answers: {msg}\n"
                        f"Progress is saved. Run the same command later to resume."
                    )
                    print(f"Tokens spent by this command: {spent_now}")
                    return finish(out, args.tag, run_meta)
                wait = retry_after(msg) if ("429" in msg or "rate limit" in msg.lower()) else None
                if wait is None or attempt == 5:
                    raise
                print(f"   rate limited, waiting {wait + 1:.0f}s")
                time.sleep(wait + 1)
        if len(cache) > before:
            append(CACHE, {"key": ans.prompt_key, "value": cache[ans.prompt_key]})
            limiter.record(ans.usage.get("total_tokens", 0))
            spent_now += ans.usage.get("total_tokens", 0) or 0
        row = score_unanswerable(ans, q) if unans else score_answer(ans, q, qset)
        append(out, row)
        flag = ("abstained" if ans.abstained else f"cited {row['citations']}") + (
            " (cached)" if ans.cached else f", {ans.usage.get('total_tokens', '?')} tokens"
        )
        print(f"[{i}/{len(todo)}] {qset}:{q.id} {flag}")
    print(f"\nTokens spent by this command: {spent_now}")
    finish(out, args.tag, run_meta)


def finish(out: Path, tag: str, run_meta: dict) -> None:
    with open(out, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    summary = summarise(rows)
    by_set = {
        s: summarise([r for r in rows if r["set"] == s]) for s in sorted({r["set"] for r in rows})
    }
    (OUT / f"{tag}_summary.json").write_text(
        json.dumps({"overall": summary, "by_set": by_set, "meta": run_meta}, indent=2)
    )
    print("\n" + json.dumps(summary, indent=2))
    for s, v in by_set.items():
        keys = (
            "retrieval_hit",
            "citation_hit",
            "false_abstention",
            "correct_abstention",
            "total_tokens_mean",
        )
        print(f"  {s}: " + ", ".join(f"{k} {v[k]}" for k in keys if k in v))
    log_mlflow(out, tag, summary, by_set, run_meta)


def log_mlflow(out: Path, tag: str, summary: dict, by_set: dict, run_meta: dict) -> None:
    import mlflow

    from third_umpire.rag.evaluation.tracking import start_experiment

    start_experiment("answer-evaluation")
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJECT_ROOT
    ).stdout.strip()
    with mlflow.start_run(run_name=tag):
        mlflow.set_tags(
            {
                "git_commit": commit,
                "format_mode": run_meta["format_mode"],
                "model": run_meta["model"],
            }
        )
        mlflow.log_params(
            {
                "overrides": json.dumps(run_meta["overrides"]),
                "reasoning_effort": run_meta["reasoning_effort"],
            }
        )
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        for s, v in by_set.items():
            mlflow.log_metrics({f"{s}.{k}": x for k, x in v.items() if isinstance(x, (int, float))})
        mlflow.log_artifact(str(out))
    print(f"\nSaved {out} and {out.with_name(tag + '_summary.json')}; MLflow run '{tag}'")


if __name__ == "__main__":
    main()
