"""Statistics for non-deterministic output.

A single run of a prompt tells you almost nothing: the same prompt and the same
model can pass once and fail the next time. Every case is therefore run k times
and scored as a pass *rate*, and two pass rates are only called different when
their confidence intervals do not overlap.

The interval is the Wilson score interval, which behaves sensibly at small k and
at rates near 0 or 1 — unlike the normal approximation, which happily produces
intervals that run past 100%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Z_95 = 1.959963984540054

Verdict = Literal["regression", "improvement", "unchanged"]


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"[{self.lo:.0%}, {self.hi:.0%}]"


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Interval:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return Interval(0.0, 1.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom
    return Interval(max(0.0, centre - margin), min(1.0, centre + margin))


def compare(
    base_successes: int,
    base_n: int,
    head_successes: int,
    head_n: int,
    min_drop: float = 0.0,
    z: float = Z_95,
) -> tuple[Verdict, Interval, Interval]:
    """Compare two pass rates.

    A regression needs two things to be true at once:

    1. the intervals do not overlap (the change is bigger than the noise), and
    2. the point estimate fell by at least ``min_drop``.

    The second condition exists so that a large k does not turn a 2% wobble into
    a build failure. Set ``min_drop=0.0`` to rely on significance alone.
    """
    base = wilson_interval(base_successes, base_n, z)
    head = wilson_interval(head_successes, head_n, z)

    base_p = base_successes / base_n if base_n else 0.0
    head_p = head_successes / head_n if head_n else 0.0

    if head.hi < base.lo and (base_p - head_p) >= min_drop:
        return "regression", base, head
    if head.lo > base.hi and (head_p - base_p) >= min_drop:
        return "improvement", base, head
    return "unchanged", base, head
