from pathlib import Path

import pytest

from promptkit.assertions import Contains, JsonPathEquals, JsonValid, LatencyUnder, Output
from promptkit.cache import Cache
from promptkit.models import Suite, render
from promptkit.mutations import MUTATIONS, applies
from promptkit.report import diff
from promptkit.runner import run_suite
from promptkit.stats import compare, wilson_interval

SUITE = Path(__file__).resolve().parents[1] / "suites" / "invoice_extraction.yaml"


# --- statistics ------------------------------------------------------------


def test_wilson_bounds_stay_inside_zero_one():
    assert wilson_interval(0, 5).lo == 0.0
    assert wilson_interval(5, 5).hi == 1.0
    assert wilson_interval(0, 0) == wilson_interval(0, 0)


def test_wilson_tightens_as_n_grows():
    small = wilson_interval(8, 10)
    large = wilson_interval(80, 100)
    assert (large.hi - large.lo) < (small.hi - small.lo)


def test_small_difference_is_not_a_regression():
    # 9/10 vs 8/10 is well inside the noise at this sample size.
    verdict, _, _ = compare(9, 10, 8, 10)
    assert verdict == "unchanged"


def test_large_drop_is_a_regression():
    verdict, _, _ = compare(20, 20, 2, 20)
    assert verdict == "regression"


def test_min_drop_suppresses_tiny_but_significant_changes():
    assert compare(1000, 1000, 980, 1000)[0] == "regression"
    assert compare(1000, 1000, 980, 1000, min_drop=0.05)[0] == "unchanged"


# --- assertions ------------------------------------------------------------


def test_json_fence_is_tolerated():
    out = Output(text='```json\n{"total": 5}\n```', latency_s=0.1)
    assert JsonValid(type="json_valid").check(out).passed
    assert JsonPathEquals(type="json_path_equals", path="total", value=5).check(out).passed


def test_prose_around_json_fails():
    out = Output(text='Sure! Here it is: {"total": 5}', latency_s=0.1)
    assert not JsonValid(type="json_valid").check(out).passed


def test_nested_path_and_list_index():
    out = Output(text='{"items": [{"price": 3}, {"price": 4}]}', latency_s=0.0)
    assert JsonPathEquals(type="json_path_equals", path="items.1.price", value=4).check(out).passed
    assert not JsonPathEquals(type="json_path_equals", path="items.9.price", value=4).check(out).passed


def test_latency_assertion():
    slow = Output(text="{}", latency_s=30.0)
    assert not LatencyUnder(type="latency_under", seconds=5).check(slow).passed


def test_contains_is_case_insensitive_by_default():
    out = Output(text="Total Amount", latency_s=0.0)
    assert Contains(type="contains", text="total").check(out).passed


# --- templating ------------------------------------------------------------


def test_render_substitutes_and_complains_about_missing_vars():
    assert render("a {{ x }} b", {"x": 1}) == "a 1 b"
    with pytest.raises(KeyError):
        render("{{ missing }}", {})


# --- end to end ------------------------------------------------------------


@pytest.fixture()
def suite():
    return Suite.load(SUITE)


@pytest.fixture()
def cache(tmp_path):
    c = Cache(path=tmp_path / "cache.db")
    yield c
    c.close()


def test_clean_suite_passes(suite, cache):
    result = run_suite(suite, cache=cache, repeats=3)
    assert result.pass_rate == 1.0
    assert result.n == len(suite.cases) * 3


def test_cache_is_used_on_a_second_run(suite, cache):
    run_suite(suite, cache=cache, repeats=2)
    second = run_suite(suite, cache=cache, repeats=2)
    assert all(r.cached for c in second.cases for r in c.runs)


@pytest.mark.parametrize(
    "name", [m for m, mut in MUTATIONS.items() if mut.expect_regression]
)
def test_each_injected_regression_is_caught(suite, cache, name):
    if not applies(suite, MUTATIONS[name]):
        pytest.skip(f"{name} does not change this suite")
    base = run_suite(suite, cache=cache, repeats=6, label="base")
    head = run_suite(MUTATIONS[name].apply(suite), cache=cache, repeats=6, label=name)
    assert diff(base, head).regressions, f"{name} slipped through"


def test_control_mutation_raises_no_alarm(suite, cache):
    base = run_suite(suite, cache=cache, repeats=6, label="base")
    head = run_suite(MUTATIONS["none"].apply(suite), cache=cache, repeats=6, label="none")
    assert not diff(base, head).regressions
