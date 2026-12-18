"""Fixed question splits for answer evaluation (decision P6-8).

- pilot: the first 10 questions of each file, used to build the grounding guard and the
  grading standard. Not used for decisions any more.
- dev: 20 more per golden set and 10 unanswerable, drawn once with a fixed seed. Prompt and
  pipeline choices are made here.
- test: everything else. Looked at only for the final report, so that the choices made on
  dev are not fitted to it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

PILOT_PER_FILE = 10
DEV_PER_GOLDEN_FILE = 20
DEV_UNANSWERABLE = 10
SEED = 13


def make_splits(files: dict[str, list[str]], unanswerable: str = "unanswerable") -> dict:
    """files maps a set name to its question ids in file order."""
    rng = random.Random(SEED)
    out: dict[str, list[str]] = {"pilot": [], "dev": [], "test": []}
    for name in sorted(files):
        ids = list(files[name])
        out["pilot"] += ids[:PILOT_PER_FILE]
        rest = ids[PILOT_PER_FILE:]
        k = DEV_UNANSWERABLE if name == unanswerable else DEV_PER_GOLDEN_FILE
        dev = set(rng.sample(rest, k))
        out["dev"] += [i for i in rest if i in dev]
        out["test"] += [i for i in rest if i not in dev]
    return out


def load_splits(path: Path) -> dict[str, set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: set(v) for k, v in data.items()}
