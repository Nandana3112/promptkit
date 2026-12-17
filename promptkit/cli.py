"""Command line interface.

    promptkit run      suites/invoice_extraction.yaml
    promptkit baseline suites/invoice_extraction.yaml
    promptkit diff     suites/invoice_extraction.yaml --fail-on-regression
    promptkit selftest suites/invoice_extraction.yaml
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .cache import Cache
from .models import ModelConfig, Suite, SuiteResult
from .mutations import MUTATIONS, applies
from .report import diff as diff_results
from .report import print_diff, print_result, to_markdown
from .runner import run_suite

app = typer.Typer(add_completion=False, help="Regression testing for LLM prompts.")
console = Console()

BASELINE_DIR = Path(".promptkit/baselines")


def _baseline_path(suite: Suite) -> Path:
    return BASELINE_DIR / f"{suite.name}.json"


def _override(suite: Suite, provider: str | None, model: str | None, temperature: float | None) -> Suite:
    cfg: ModelConfig = suite.model
    updates = {}
    if provider:
        updates["provider"] = provider
    if model:
        updates["name"] = model
    if temperature is not None:
        updates["temperature"] = temperature
    if updates:
        suite = suite.model_copy(update={"model": cfg.model_copy(update=updates)})
    return suite


@app.command()
def run(
    suite_path: Path = typer.Argument(..., help="Path to a suite YAML file."),
    provider: str = typer.Option(None, help="Override the provider."),
    model: str = typer.Option(None, help="Override the model name."),
    temperature: float = typer.Option(None, help="Override the temperature."),
    repeats: int = typer.Option(None, "-k", help="Runs per case."),
    no_cache: bool = typer.Option(False, help="Ignore the response cache."),
    out: Path = typer.Option(None, help="Write the result JSON here."),
    label: str = typer.Option("current", help="Label for this run."),
):
    """Run a suite and print per-case pass rates."""
    suite = _override(Suite.load(suite_path), provider, model, temperature)
    cache = Cache(enabled=not no_cache)
    result = run_suite(suite, cache=cache, repeats=repeats, label=label)
    cache.close()
    print_result(result, console)
    if out:
        result.save(out)
        console.print(f"[dim]written to {out}[/dim]")


@app.command()
def baseline(
    suite_path: Path = typer.Argument(...),
    provider: str = typer.Option(None),
    model: str = typer.Option(None),
    temperature: float = typer.Option(None),
    repeats: int = typer.Option(None, "-k"),
):
    """Record the current behaviour as the baseline to compare against."""
    suite = _override(Suite.load(suite_path), provider, model, temperature)
    cache = Cache()
    result = run_suite(suite, cache=cache, repeats=repeats, label="baseline")
    cache.close()
    path = _baseline_path(suite)
    result.save(path)
    print_result(result, console)
    console.print(f"[green]baseline saved to {path}[/green]")


@app.command()
def diff(
    suite_path: Path = typer.Argument(...),
    base: Path = typer.Option(None, help="Baseline JSON. Defaults to the recorded baseline."),
    provider: str = typer.Option(None),
    model: str = typer.Option(None),
    temperature: float = typer.Option(None),
    repeats: int = typer.Option(None, "-k"),
    min_drop: float = typer.Option(0.0, help="Also require a drop of at least this much."),
    fail_on_regression: bool = typer.Option(False, help="Exit 1 if anything regressed."),
    markdown: Path = typer.Option(None, help="Write a Markdown report here (for a PR comment)."),
):
    """Run a suite and compare it against the baseline."""
    suite = _override(Suite.load(suite_path), provider, model, temperature)
    base_path = base or _baseline_path(suite)
    if not base_path.exists():
        console.print(f"[red]no baseline at {base_path} — run `promptkit baseline` first[/red]")
        raise typer.Exit(2)

    base_result = SuiteResult.load(base_path)
    cache = Cache()
    head_result = run_suite(suite, cache=cache, repeats=repeats, label="current")
    cache.close()

    d = diff_results(base_result, head_result, min_drop=min_drop)
    print_diff(d, console)

    if markdown:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(to_markdown(d), encoding="utf-8")
        console.print(f"[dim]markdown written to {markdown}[/dim]")

    if d.regressions and fail_on_regression:
        console.print(f"[red]{len(d.regressions)} regression(s)[/red]")
        raise typer.Exit(1)


@app.command()
def selftest(
    suite_path: Path = typer.Argument(...),
    repeats: int = typer.Option(8, "-k", help="Runs per case. More k, tighter intervals."),
    min_drop: float = typer.Option(0.0),
    trials: int = typer.Option(1, help="Repeat the whole study this many times."),
):
    """Measure the harness itself.

    Injects known regressions into the suite and reports how many it catches,
    plus the false-alarm rate from an unmutated control. This is the number
    worth putting on a CV — a suite that has never caught anything proves
    nothing.
    """
    suite = Suite.load(suite_path)
    cache = Cache()

    base_result = run_suite(suite, cache=cache, repeats=repeats, label="baseline")
    console.print(f"[dim]baseline pass rate {base_result.pass_rate:.0%}[/dim]\n")

    table = Table(title=f"Injection study — {suite.name} (k={repeats}, trials={trials})")
    table.add_column("mutation")
    table.add_column("what it does", overflow="fold")
    table.add_column("should flag", justify="center")
    table.add_column("flagged", justify="center")
    table.add_column("cases hit", justify="right")
    table.add_column("verdict", justify="center")

    detected = expected = false_alarms = controls = 0

    for mutation in MUTATIONS.values():
        if not applies(suite, mutation):
            table.add_row(
                mutation.name,
                mutation.description,
                "yes" if mutation.expect_regression else "no",
                "—",
                "—",
                "[dim]n/a for this suite[/dim]",
            )
            continue

        hits = 0
        for trial in range(trials):
            mutated = mutation.apply(suite)
            head = run_suite(
                mutated,
                cache=cache,
                repeats=repeats,
                label=f"{mutation.name}#{trial}",
            )
            d = diff_results(base_result, head, min_drop=min_drop)
            if d.regressions:
                hits += 1
                flagged_cases = len(d.regressions)
            else:
                flagged_cases = 0

        caught = hits > 0
        if mutation.expect_regression:
            expected += 1
            detected += int(caught)
            verdict = "[green]caught[/green]" if caught else "[red]MISSED[/red]"
        else:
            controls += 1
            false_alarms += int(caught)
            verdict = "[red]FALSE ALARM[/red]" if caught else "[green]quiet[/green]"

        table.add_row(
            mutation.name,
            mutation.description,
            "yes" if mutation.expect_regression else "no",
            f"{hits}/{trials}",
            str(flagged_cases),
            verdict,
        )

    cache.close()
    console.print(table)

    sensitivity = detected / expected if expected else 0.0
    far = false_alarms / controls if controls else 0.0
    console.print(
        f"\nsensitivity {sensitivity:.0%} ({detected}/{expected} injected regressions caught)   "
        f"false-alarm rate {far:.0%} ({false_alarms}/{controls} controls)"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
