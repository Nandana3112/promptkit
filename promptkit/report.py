"""Reports: a terminal view for you, a Markdown view for the pull request."""

from __future__ import annotations

from dataclasses import dataclass

from rich.console import Console
from rich.table import Table

from .models import SuiteResult
from .stats import Verdict, compare, wilson_interval

ICON = {"regression": "🔴", "improvement": "🟢", "unchanged": "⚪"}


@dataclass
class CaseDiff:
    case_id: str
    verdict: Verdict
    base_rate: float
    head_rate: float
    base_interval: str
    head_interval: str
    sample_failure: str = ""


@dataclass
class SuiteDiff:
    suite: str
    base_label: str
    head_label: str
    prompt_changed: bool
    model_changed: bool
    base_rate: float
    head_rate: float
    cases: list[CaseDiff]

    @property
    def regressions(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.verdict == "regression"]

    @property
    def improvements(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.verdict == "improvement"]


def diff(base: SuiteResult, head: SuiteResult, min_drop: float = 0.0) -> SuiteDiff:
    cases: list[CaseDiff] = []
    for head_case in head.cases:
        base_case = base.case(head_case.case_id)
        if base_case is None:
            # A new case has no baseline, so it cannot have regressed.
            interval = wilson_interval(head_case.successes, head_case.n)
            cases.append(
                CaseDiff(
                    case_id=head_case.case_id,
                    verdict="unchanged",
                    base_rate=float("nan"),
                    head_rate=head_case.pass_rate,
                    base_interval="new",
                    head_interval=str(interval),
                )
            )
            continue

        verdict, base_iv, head_iv = compare(
            base_case.successes, base_case.n, head_case.successes, head_case.n, min_drop
        )
        failure = next((f for r in head_case.runs for f in r.failures), "")
        cases.append(
            CaseDiff(
                case_id=head_case.case_id,
                verdict=verdict,
                base_rate=base_case.pass_rate,
                head_rate=head_case.pass_rate,
                base_interval=str(base_iv),
                head_interval=str(head_iv),
                sample_failure=failure,
            )
        )

    return SuiteDiff(
        suite=head.suite,
        base_label=base.label or "baseline",
        head_label=head.label or "current",
        prompt_changed=base.prompt_fingerprint != head.prompt_fingerprint,
        model_changed=base.model.model_dump() != head.model.model_dump(),
        base_rate=base.pass_rate,
        head_rate=head.pass_rate,
        cases=cases,
    )


def print_result(result: SuiteResult, console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title=f"{result.suite} — {result.model.name} (k={result.repeats})")
    table.add_column("case")
    table.add_column("pass", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("mean latency", justify="right")
    table.add_column("first failure", overflow="fold")

    for case in result.cases:
        interval = wilson_interval(case.successes, case.n)
        failure = next((f for r in case.runs for f in r.failures), "")
        rate = case.pass_rate
        colour = "green" if rate == 1 else "yellow" if rate >= 0.5 else "red"
        table.add_row(
            case.case_id,
            f"[{colour}]{case.successes}/{case.n}[/{colour}]",
            str(interval),
            f"{case.mean_latency:.2f}s",
            failure,
        )

    console.print(table)
    console.print(f"overall: {result.pass_rate:.0%} ({result.successes}/{result.n})")


def print_diff(d: SuiteDiff, console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title=f"{d.suite}: {d.base_label} → {d.head_label}")
    table.add_column("")
    table.add_column("case")
    table.add_column("base", justify="right")
    table.add_column("head", justify="right")
    table.add_column("intervals", justify="right")
    table.add_column("first failure", overflow="fold")

    for case in sorted(d.cases, key=lambda c: c.verdict != "regression"):
        table.add_row(
            ICON[case.verdict],
            case.case_id,
            "new" if case.base_interval == "new" else f"{case.base_rate:.0%}",
            f"{case.head_rate:.0%}",
            f"{case.base_interval} → {case.head_interval}",
            case.sample_failure,
        )

    console.print(table)
    what_moved = []
    if d.prompt_changed:
        what_moved.append("prompt changed")
    if d.model_changed:
        what_moved.append("model config changed")
    console.print(
        f"overall {d.base_rate:.0%} → {d.head_rate:.0%}"
        + (f"  ({', '.join(what_moved)})" if what_moved else "")
    )


def to_markdown(d: SuiteDiff) -> str:
    lines = [f"### promptkit — `{d.suite}`", ""]

    if d.regressions:
        lines.append(f"**{len(d.regressions)} regression(s)** against `{d.base_label}`.")
    else:
        lines.append(f"No regressions against `{d.base_label}`.")

    moved = []
    if d.prompt_changed:
        moved.append("prompt text changed")
    if d.model_changed:
        moved.append("model config changed")
    if moved:
        lines.append(f"_{'; '.join(moved)}_")

    lines += [
        "",
        f"Overall pass rate: {d.base_rate:.0%} → **{d.head_rate:.0%}**",
        "",
        "| | case | base | head | 95% CI base → head | first failure |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case in sorted(d.cases, key=lambda c: c.verdict != "regression"):
        base = "new" if case.base_interval == "new" else f"{case.base_rate:.0%}"
        failure = case.sample_failure.replace("|", "\\|")[:80]
        lines.append(
            f"| {ICON[case.verdict]} | `{case.case_id}` | {base} | {case.head_rate:.0%} "
            f"| {case.base_interval} → {case.head_interval} | {failure} |"
        )

    lines += [
        "",
        "<sub>A case is only called a regression when the two confidence intervals "
        "do not overlap, so ordinary run-to-run noise does not fail the build.</sub>",
    ]
    return "\n".join(lines)
