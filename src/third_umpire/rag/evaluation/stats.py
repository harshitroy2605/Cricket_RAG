"""Is a difference between two strategies real, or noise from a small question set?

- Wilson interval: a 95% range for a hit rate measured on n questions. With 70
  questions a hit rate of 0.80 has a range of roughly 0.69-0.88, so a 0.03 gap
  between two strategies is usually inside the noise.
- Exact McNemar test: compares two strategies on the SAME questions. Only the
  questions where they disagree matter (b = only A hit, c = only B hit). If the
  strategies were equally good, b and c would be a fair coin split; p is the chance of
  a split at least this lopsided. p < 0.05 is the usual bar for "probably real".
  Paired tests are more sensitive than comparing two intervals.
"""

from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """(only_a, only_b, two-sided p) for paired binary outcomes on the same questions."""
    if len(a) != len(b):
        raise ValueError("paired results must cover the same questions")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)
