"""Suite definition and result records."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .assertions import Assertion

_VAR = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def render(template: str, variables: dict[str, Any]) -> str:
    """Substitute ``{{ name }}``. Deliberately not a full template language:
    a prompt that needs loops and conditionals is a prompt that is hard to
    reason about when it regresses."""

    def sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            raise KeyError(f"prompt variable {key!r} not supplied by the case")
        return str(variables[key])

    return _VAR.sub(sub, template)


class ModelConfig(BaseModel):
    provider: Literal["fake", "gemini", "anthropic", "openai"] = "fake"
    name: str = "fake-1"
    temperature: float = 0.0
    max_tokens: int = 1024


class Case(BaseModel):
    id: str
    vars: dict[str, Any] = Field(default_factory=dict)
    assertions: list[Assertion]
    weight: float = 1.0


class Suite(BaseModel):
    name: str
    prompt: str
    system: str | None = None
    model: ModelConfig = Field(default_factory=ModelConfig)
    repeats: int = 5
    cases: list[Case]

    @classmethod
    def load(cls, path: str | Path) -> "Suite":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def fingerprint(self) -> str:
        """Identifies the prompt text itself, so a report can say whether the
        prompt changed or only the model did."""
        blob = (self.system or "") + "\x00" + self.prompt
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


class RunRecord(BaseModel):
    """One of the k repeats of one case."""

    repeat: int
    passed: bool
    latency_s: float
    cached: bool = False
    failures: list[str] = Field(default_factory=list)
    output_preview: str = ""


class CaseResult(BaseModel):
    case_id: str
    runs: list[RunRecord]

    @property
    def n(self) -> int:
        return len(self.runs)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.runs if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.successes / self.n if self.n else 0.0

    @property
    def mean_latency(self) -> float:
        return sum(r.latency_s for r in self.runs) / self.n if self.n else 0.0


class SuiteResult(BaseModel):
    suite: str
    prompt_fingerprint: str
    model: ModelConfig
    repeats: int
    label: str = ""
    cases: list[CaseResult]

    @property
    def successes(self) -> int:
        return sum(c.successes for c in self.cases)

    @property
    def n(self) -> int:
        return sum(c.n for c in self.cases)

    @property
    def pass_rate(self) -> float:
        return self.successes / self.n if self.n else 0.0

    def case(self, case_id: str) -> CaseResult | None:
        return next((c for c in self.cases if c.case_id == case_id), None)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SuiteResult":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
