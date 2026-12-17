"""Deliberate regressions, for measuring the harness itself.

A test suite that has never caught anything is not evidence of quality — it
might simply be blind. So the harness ships with known breakages it can be
pointed at: each mutation damages a suite in a way that happens for real, and
one mutation (``none``) changes nothing at all, which is how the false-alarm
rate gets measured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .models import Suite


@dataclass(frozen=True)
class Mutation:
    name: str
    description: str
    expect_regression: bool
    apply: Callable[[Suite], Suite]


def _drop_format_instruction(suite: Suite) -> Suite:
    """Delete the line that pins the output format — the single most common
    way a prompt edit breaks downstream parsing."""
    kept = [
        line
        for line in suite.prompt.splitlines()
        if not re.search(r"only json|json only", line, re.I)
    ]
    return suite.model_copy(update={"prompt": "\n".join(kept)})


def _raise_temperature(suite: Suite) -> Suite:
    return suite.model_copy(update={"model": suite.model.model_copy(update={"temperature": 1.4})})


def _truncate_prompt(suite: Suite) -> Suite:
    """Simulates a prompt that lost its context — a templating bug, a token
    budget cut, a variable that silently rendered empty."""
    text = suite.prompt
    return suite.model_copy(update={"prompt": text[: max(40, int(len(text) * 0.3))]})


def _weaken_examples(suite: Suite) -> Suite:
    """Strip few-shot examples, keeping the instructions."""
    kept = re.sub(r"(?is)\nexamples?:.*?(?=\n[A-Z][a-z]+:|\Z)", "\n", suite.prompt)
    return suite.model_copy(update={"prompt": kept})


def _identity(suite: Suite) -> Suite:
    return suite.model_copy()


def applies(suite: Suite, mutation: Mutation) -> bool:
    """Does this mutation actually change the suite?

    ``weaken_examples`` on a prompt with no examples changes nothing, and a
    harness that scored that as a miss would be punishing itself for a test it
    was never given. An inapplicable mutation is reported as such instead of
    counted either way.
    """
    if mutation.name == "none":
        return True
    mutated = mutation.apply(suite)
    return (
        mutated.fingerprint() != suite.fingerprint()
        or mutated.model.model_dump() != suite.model.model_dump()
    )


MUTATIONS: dict[str, Mutation] = {
    m.name: m
    for m in [
        Mutation("none", "no change at all (false-alarm control)", False, _identity),
        Mutation("drop_format_instruction", "remove the 'only JSON' instruction", True, _drop_format_instruction),
        Mutation("raise_temperature", "temperature 0.0 → 1.4", True, _raise_temperature),
        Mutation("truncate_prompt", "keep only the first 30% of the prompt", True, _truncate_prompt),
        Mutation("weaken_examples", "remove few-shot examples", True, _weaken_examples),
    ]
}
