"""Write eval/golden/splits.json (pilot / dev / test question ids). Run once; commit it.

uv run python scripts/make_splits.py
"""

import json

from third_umpire.config import PROJECT_ROOT
from third_umpire.rag.evaluation.golden import load_golden, load_unanswerable
from third_umpire.rag.evaluation.splits import make_splits

GOLDEN = PROJECT_ROOT / "eval" / "golden"


def main() -> None:
    files = {
        "original": [q.id for q in load_golden(GOLDEN / "rules_v1.jsonl")],
        "chatgpt": [q.id for q in load_golden(GOLDEN / "rules_ext_chatgpt.jsonl")],
        "gemini": [q.id for q in load_golden(GOLDEN / "rules_ext_gemini.jsonl")],
        "unanswerable": [q.id for q in load_unanswerable(GOLDEN / "rules_unanswerable_v1.jsonl")],
    }
    splits = make_splits(files)
    path = GOLDEN / "splits.json"
    path.write_text(json.dumps(splits, indent=1))
    print({k: len(v) for k, v in splits.items()}, "->", path)


if __name__ == "__main__":
    main()
