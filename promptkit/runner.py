"""Suite execution: k repeats per case, run concurrently, scored independently."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .assertions import Output
from .cache import Cache, cache_key
from .models import Case, CaseResult, RunRecord, Suite, SuiteResult, render
from .providers import Provider, build_judge, build_provider


@dataclass
class _Job:
    case: Case
    repeat: int
    prompt: str


def run_suite(
    suite: Suite,
    provider: Provider | None = None,
    cache: Cache | None = None,
    repeats: int | None = None,
    workers: int = 8,
    label: str = "",
    judge=None,
) -> SuiteResult:
    provider = provider or build_provider(suite.model)
    cache = cache if cache is not None else Cache()
    k = repeats or suite.repeats

    needs_judge = any(a.type == "judge" for c in suite.cases for a in c.assertions)
    if needs_judge and judge is None:
        judge = build_judge(suite.model)

    jobs: list[_Job] = []
    for case in suite.cases:
        prompt = render(suite.prompt, case.vars)
        for repeat in range(k):
            jobs.append(_Job(case, repeat, prompt))

    def execute(job: _Job) -> tuple[str, RunRecord]:
        key = cache_key(suite.system, job.prompt, suite.model, job.repeat)
        hit = cache.get(key)
        if hit is not None:
            text, latency = hit
            cached = True
        else:
            started = time.perf_counter()
            text = provider.complete(suite.system, job.prompt, suite.model, seed=job.repeat)
            latency = time.perf_counter() - started
            cache.put(key, text, latency)
            cached = False

        out = Output(text=text, latency_s=latency, judge=judge)
        failures = []
        for assertion in job.case.assertions:
            result = assertion.check(out)
            if not result.passed:
                failures.append(f"{result.name}: {result.detail}" if result.detail else result.name)

        record = RunRecord(
            repeat=job.repeat,
            passed=not failures,
            latency_s=latency,
            cached=cached,
            failures=failures,
            output_preview=text[:200].replace("\n", " "),
        )
        return job.case.id, record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(execute, jobs))

    by_case: dict[str, list[RunRecord]] = {c.id: [] for c in suite.cases}
    for case_id, record in outcomes:
        by_case[case_id].append(record)

    return SuiteResult(
        suite=suite.name,
        prompt_fingerprint=suite.fingerprint(),
        model=suite.model,
        repeats=k,
        label=label,
        cases=[
            CaseResult(case_id=c.id, runs=sorted(by_case[c.id], key=lambda r: r.repeat))
            for c in suite.cases
        ],
    )
