# promptkit

Regression testing for LLM prompts.

You change a prompt to fix one case and silently break four others. You move from one model version to the next and quality shifts in ways nobody notices for a fortnight. There is no `pytest` for this, so this is one.

A suite is a prompt, a model config and a set of labelled cases. Each case runs *k* times, is scored by assertions, and gets a pass rate with a confidence interval. A change is only called a regression when the intervals stop overlapping — so ordinary run-to-run noise does not fail the build.

It ships with a simulated provider, so everything below runs with no API key.

## Install

```bash
pip install -e ".[dev]"
```

## Use

```bash
promptkit run      suites/invoice_extraction.yaml      # pass rates now
promptkit baseline suites/invoice_extraction.yaml      # record current behaviour
promptkit diff     suites/invoice_extraction.yaml --fail-on-regression
promptkit selftest suites/invoice_extraction.yaml -k 8 # measure the harness itself
```

Point it at a real model:

```bash
export GEMINI_API_KEY=...
promptkit diff suites/invoice_extraction.yaml --provider gemini --model gemini-flash-latest
```

LM Studio or any other OpenAI-compatible server:

```bash
export OPENAI_BASE_URL=http://localhost:1234/v1
promptkit run suites/invoice_extraction.yaml --provider openai --model local-model
```

## A suite

```yaml
name: invoice_extraction
model: { provider: gemini, name: gemini-flash-latest, temperature: 0.0 }
repeats: 5

prompt: |
  Extract the invoice fields. Return only JSON.
  Document:
  {{ invoice_text }}

cases:
  - id: clean_invoice_de
    vars:
      invoice_text: "Invoice Number: INV-2026-0042 ..."
    assertions:
      - type: json_valid
      - type: json_schema
        schema: { type: object, required: [invoice_number, total] }
      - type: json_path_equals
        path: total
        value: 1190.0
      - type: latency_under
        seconds: 15
```

## Assertions, cheapest first

| Tier | Types | Cost |
| --- | --- | --- |
| Deterministic | `json_valid`, `json_schema`, `json_path_equals`, `json_path_in`, `json_path_present`, `contains`, `not_contains`, `regex`, `latency_under`, `length_under` | free |
| Semantic | `similarity` (embeddings if `sentence-transformers` is installed, lexical otherwise) | cheap |
| Judge | `judge` — another model scores against a rubric | a paid call per check |

The judge tier is last on purpose. A judge is itself noisy, slow and billable, so anything expressible as a schema check or a regex belongs above it. Most of the engineering in a harness like this is pushing assertions *down* a tier.

## Why the statistics

The same prompt and the same model can pass once and fail the next time, so one run is not evidence. Each case runs k times and is scored as a pass rate, with a Wilson score interval around it — Wilson rather than the normal approximation because it behaves at small k and at rates near 0 and 1.

Two consequences worth knowing:

- **Small k is deliberately deaf.** At k=5, 100% → 40% does not clear the bar; the intervals still overlap. Raise k when a case matters. The report prints the intervals so you can see why something was let through.
- **Large k is deliberately loud**, which can be its own nuisance. `--min-drop 0.05` adds a second condition: significant *and* down by at least five points.

## Measuring the harness

A test suite that has never caught anything might be good, or might be blind. `promptkit selftest` tells them apart: it injects known breakages and reports what was caught, with an unmutated control to measure false alarms.

```
Injection study — invoice_extraction (k=8, trials=1)
mutation                  what it does                            should flag  flagged  verdict
none                      no change at all (false-alarm control)  no           0/1      quiet
drop_format_instruction   remove the 'only JSON' instruction      yes          1/1      caught
raise_temperature         temperature 0.0 → 1.4                   yes          1/1      caught
truncate_prompt           keep only the first 30% of the prompt   yes          1/1      caught
weaken_examples           remove few-shot examples                yes          1/1      caught

sensitivity 100% (4/4 injected regressions caught)   false-alarm rate 0% (0/1 controls)
```

A mutation that does not change a given suite — stripping examples from a prompt that has none — is reported as not applicable rather than scored as a miss.

## Caching

Responses are cached in SQLite, keyed on provider, model, temperature, max tokens, the rendered prompt, the system prompt and the repeat index. Re-running after an unrelated change costs nothing. The repeat index is part of the key on purpose: repeat 3 is a different sample from repeat 1, and merging them would destroy the variance the statistics rest on.

`--no-cache` bypasses it.

## In CI

`.github/workflows/promptkit.yml` runs the suite on each pull request and posts the diff as a comment. The baseline lives in `.promptkit/baselines/` and is committed, so a deliberate quality change is reviewed like any other diff.

## Layout

```
promptkit/
  models.py       suite and result schemas, prompt templating
  assertions.py   the three tiers
  providers.py    gemini, anthropic, openai-compatible, simulator
  cache.py        sqlite response cache
  runner.py       k repeats per case, run concurrently
  stats.py        Wilson intervals and the regression rule
  report.py       terminal and markdown output
  mutations.py    deliberate breakages for the self-test
  cli.py          run / baseline / diff / selftest
suites/           example suites
tests/            pytest
```

## Limits

- Prompt templating is `{{ name }}` substitution only. A prompt needing loops and conditionals is a prompt that is hard to reason about when it regresses.
- Cost is not tracked yet; latency is. Token accounting per provider is the obvious next addition.
- The judge tier has no inter-rater calibration. If you lean on it, sample some judgements by hand before you trust the number.
