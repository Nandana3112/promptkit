"""Assertions, cheapest tier first.

Three tiers, and the whole design pushes work down to the cheapest one:

  deterministic  json_valid, json_schema, json_path, contains, regex, latency
  semantic       similarity against a reference answer
  judge          an LLM scores the output against a rubric

The judge tier is last on purpose. A judge is itself a noisy, paid, slow model
call, so anything expressible as a schema check or a regex belongs above it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable, Literal, Union

import jsonschema
from pydantic import BaseModel, Field
from typing_extensions import Annotated


# --------------------------------------------------------------------------- #
# What an assertion is handed
# --------------------------------------------------------------------------- #


@dataclass
class Output:
    """One model response, plus lazily parsed JSON."""

    text: str
    latency_s: float
    judge: Callable[[str, str], float] | None = None
    _parsed: Any = field(default=None, repr=False)
    _parse_tried: bool = field(default=False, repr=False)

    @property
    def json_value(self) -> Any:
        """Parsed JSON, or None. Tolerates a ```json fence, nothing more."""
        if not self._parse_tried:
            self._parse_tried = True
            raw = self.text.strip()
            fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
            if fence:
                raw = fence.group(1).strip()
            try:
                self._parsed = json.loads(raw)
            except (ValueError, TypeError):
                self._parsed = None
        return self._parsed


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    detail: str = ""


def _dig(value: Any, path: str) -> tuple[bool, Any]:
    """Walk a dotted path. ``items.0.price`` indexes lists as well as dicts."""
    cur = value
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.lstrip("-").isdigit():
            idx = int(part)
            if -len(cur) <= idx < len(cur):
                cur = cur[idx]
            else:
                return False, None
        else:
            return False, None
    return True, cur


# --------------------------------------------------------------------------- #
# Tier 1 — deterministic
# --------------------------------------------------------------------------- #


class _Base(BaseModel):
    def check(self, out: Output) -> AssertionResult:  # pragma: no cover
        raise NotImplementedError

    def _ok(self, passed: bool, detail: str = "") -> AssertionResult:
        return AssertionResult(self.__class__.__name__, passed, detail)


class JsonValid(_Base):
    type: Literal["json_valid"]

    def check(self, out: Output) -> AssertionResult:
        ok = out.json_value is not None
        return self._ok(ok, "" if ok else "output is not JSON")


class JsonSchema(_Base):
    type: Literal["json_schema"]
    schema_: dict[str, Any] = Field(alias="schema")

    model_config = {"populate_by_name": True}

    def check(self, out: Output) -> AssertionResult:
        value = out.json_value
        if value is None:
            return self._ok(False, "output is not JSON")
        try:
            jsonschema.validate(value, self.schema_)
        except jsonschema.ValidationError as exc:
            return self._ok(False, exc.message[:160])
        return self._ok(True)


class JsonPathEquals(_Base):
    type: Literal["json_path_equals"]
    path: str
    value: Any

    def check(self, out: Output) -> AssertionResult:
        parsed = out.json_value
        if parsed is None:
            return self._ok(False, "output is not JSON")
        found, actual = _dig(parsed, self.path)
        if not found:
            return self._ok(False, f"{self.path} missing")
        return self._ok(actual == self.value, f"{self.path}={actual!r}")


class JsonPathIn(_Base):
    type: Literal["json_path_in"]
    path: str
    options: list[Any]

    def check(self, out: Output) -> AssertionResult:
        parsed = out.json_value
        if parsed is None:
            return self._ok(False, "output is not JSON")
        found, actual = _dig(parsed, self.path)
        if not found:
            return self._ok(False, f"{self.path} missing")
        return self._ok(actual in self.options, f"{self.path}={actual!r}")


class JsonPathPresent(_Base):
    type: Literal["json_path_present"]
    path: str

    def check(self, out: Output) -> AssertionResult:
        parsed = out.json_value
        if parsed is None:
            return self._ok(False, "output is not JSON")
        found, _ = _dig(parsed, self.path)
        return self._ok(found, f"{self.path} missing" if not found else "")


class Contains(_Base):
    type: Literal["contains"]
    text: str
    ignore_case: bool = True

    def check(self, out: Output) -> AssertionResult:
        hay = out.text.lower() if self.ignore_case else out.text
        needle = self.text.lower() if self.ignore_case else self.text
        return self._ok(needle in hay, f"missing {self.text!r}")


class NotContains(_Base):
    type: Literal["not_contains"]
    text: str
    ignore_case: bool = True

    def check(self, out: Output) -> AssertionResult:
        hay = out.text.lower() if self.ignore_case else out.text
        needle = self.text.lower() if self.ignore_case else self.text
        return self._ok(needle not in hay, f"found {self.text!r}")


class Regex(_Base):
    type: Literal["regex"]
    pattern: str

    def check(self, out: Output) -> AssertionResult:
        ok = re.search(self.pattern, out.text, re.S) is not None
        return self._ok(ok, f"no match for {self.pattern!r}")


class LatencyUnder(_Base):
    type: Literal["latency_under"]
    seconds: float

    def check(self, out: Output) -> AssertionResult:
        ok = out.latency_s <= self.seconds
        return self._ok(ok, f"{out.latency_s:.2f}s")


class LengthUnder(_Base):
    type: Literal["length_under"]
    chars: int

    def check(self, out: Output) -> AssertionResult:
        n = len(out.text)
        return self._ok(n <= self.chars, f"{n} chars")


# --------------------------------------------------------------------------- #
# Tier 2 — semantic
# --------------------------------------------------------------------------- #


class Similarity(_Base):
    """Similarity to a reference answer.

    Uses sentence-transformers when it is installed, and falls back to a
    character-level ratio otherwise. The fallback is weaker, so the threshold
    means something slightly different in each mode — the report says which ran.
    """

    type: Literal["similarity"]
    reference: str
    threshold: float = 0.8

    def check(self, out: Output) -> AssertionResult:
        score, mode = _similarity(out.text, self.reference)
        return self._ok(score >= self.threshold, f"{mode} score={score:.2f}")


_ST_MODEL = None
_ST_TRIED = False


def _similarity(a: str, b: str) -> tuple[float, str]:
    global _ST_MODEL, _ST_TRIED
    if not _ST_TRIED:
        _ST_TRIED = True
        try:  # pragma: no cover - optional dependency
            from sentence_transformers import SentenceTransformer

            _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _ST_MODEL = None
    if _ST_MODEL is not None:  # pragma: no cover - optional dependency
        import numpy as np

        va, vb = _ST_MODEL.encode([a, b])
        cos = float(va @ vb / ((np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0))
        return cos, "embedding"
    return SequenceMatcher(None, a, b).ratio(), "lexical"


# --------------------------------------------------------------------------- #
# Tier 3 — judge
# --------------------------------------------------------------------------- #


class Judge(_Base):
    """Last resort: another model scores the output against a rubric.

    Expensive and noisy. Reach for it only when the property you care about
    cannot be written as a schema, a path check or a regex.
    """

    type: Literal["judge"]
    rubric: str
    threshold: float = 0.7

    def check(self, out: Output) -> AssertionResult:
        if out.judge is None:
            return self._ok(False, "no judge configured")
        score = out.judge(out.text, self.rubric)
        return self._ok(score >= self.threshold, f"score={score:.2f}")


Assertion = Annotated[
    Union[
        JsonValid,
        JsonSchema,
        JsonPathEquals,
        JsonPathIn,
        JsonPathPresent,
        Contains,
        NotContains,
        Regex,
        LatencyUnder,
        LengthUnder,
        Similarity,
        Judge,
    ],
    Field(discriminator="type"),
]
