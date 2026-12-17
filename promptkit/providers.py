"""Model providers.

Four of them. Three talk to real APIs over plain HTTP — no vendor SDKs, so the
dependency list stays short and a new provider is about twenty lines. The
fourth is a simulator that needs no key, so the test suite and the self-test
study below run anywhere, including in CI.
"""

from __future__ import annotations

import json
import os
import random
import re
from typing import Protocol

import httpx

from .models import ModelConfig


class Provider(Protocol):
    def complete(self, system: str | None, prompt: str, cfg: ModelConfig, seed: int) -> str:
        ...


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #

_FIELD_LINE = re.compile(r"^\s*([A-Za-z][A-Za-z ]+):\s*(.+?)\s*$", re.M)


class FakeProvider:
    """A deterministic stand-in that behaves the way a real model behaves in
    the ways that matter here:

    * it follows an instruction when the instruction is present, and stops
      following it when the instruction is removed;
    * it degrades as temperature rises, dropping fields at random;
    * it produces nothing useful when the prompt is truncated.

    That is enough to exercise the harness end to end, and it means the
    injection study in ``promptkit selftest`` produces real numbers without a
    single paid API call.
    """

    key_map = {
        "invoice number": "invoice_number",
        "date": "date",
        "vendor": "vendor",
        "net amount": "net_amount",
        "vat": "vat",
        "total": "total",
        "currency": "currency",
    }

    def complete(self, system: str | None, prompt: str, cfg: ModelConfig, seed: int) -> str:
        rng = random.Random(seed)

        # A badly truncated prompt leaves the model with nothing to work from.
        if len(prompt) < 180:
            return ""

        fields: dict[str, object] = {}
        for raw_key, raw_value in _FIELD_LINE.findall(prompt):
            key = self.key_map.get(raw_key.strip().lower())
            if not key:
                continue
            value = raw_value.strip()
            if key in {"net_amount", "vat", "total"}:
                # Few-shot examples are what pin the number format. Without
                # them the simulated model hands back the string as printed,
                # separators and all — which is what real models do too.
                if "example" not in prompt.lower():
                    fields[key] = value
                    continue
                cleaned = value.replace(",", "").replace("EUR", "").replace("€", "").strip()
                try:
                    fields[key] = float(cleaned)
                except ValueError:
                    fields[key] = value
            else:
                fields[key] = value

        if not fields:
            # Not the invoice task — fall back to a plausible summary.
            return self._summarise(prompt, cfg, rng)

        # Higher temperature, more dropped fields.
        drop_p = min(0.85, max(0.0, cfg.temperature) * 0.55)
        for key in list(fields):
            if key != "total" and rng.random() < drop_p:
                del fields[key]

        body = json.dumps(fields, ensure_ascii=False)

        # The instruction is what keeps the output parseable. Remove it and the
        # model wraps the JSON in chat, which is exactly the regression the
        # harness has to catch.
        if "only json" not in prompt.lower():
            return f"Sure! Here is what I found in the invoice:\n\n{body}\n\nLet me know if you need anything else."
        return body

    def _summarise(self, prompt: str, cfg: ModelConfig, rng: random.Random) -> str:
        source = prompt.split("Text:")[-1].strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source) if s.strip()]
        keep = max(1, min(2, len(sentences)))
        summary = " ".join(sentences[:keep])
        if "one sentence" in prompt.lower():
            summary = sentences[0] if sentences else summary
        if cfg.temperature > 0.9 and rng.random() < 0.5:
            summary += " " + " ".join(sentences[keep : keep + 3])
        return summary[:600]


# --------------------------------------------------------------------------- #
# Real providers
# --------------------------------------------------------------------------- #


class GeminiProvider:
    endpoint = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str | None = None, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout = timeout

    def complete(self, system: str | None, prompt: str, cfg: ModelConfig, seed: int) -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": cfg.temperature,
                "maxOutputTokens": cfg.max_tokens,
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        resp = httpx.post(
            self.endpoint.format(model=cfg.name),
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        parts = data["candidates"][0]["content"].get("parts", [])
        return "".join(p.get("text", "") for p in parts)


class AnthropicProvider:
    endpoint = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str | None = None, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout = timeout

    def complete(self, system: str | None, prompt: str, cfg: ModelConfig, seed: int) -> str:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        payload: dict = {
            "model": cfg.name,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        resp = httpx.post(
            self.endpoint,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


class OpenAICompatProvider:
    """Anything that speaks /v1/chat/completions — OpenAI, LM Studio, Ollama,
    vLLM. Point OPENAI_BASE_URL at http://localhost:1234/v1 for LM Studio."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "not-needed")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout

    def complete(self, system: str | None, prompt: str, cfg: ModelConfig, seed: int) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": cfg.name,
                "messages": messages,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def build_provider(cfg: ModelConfig) -> Provider:
    if cfg.provider == "fake":
        return FakeProvider()
    if cfg.provider == "gemini":
        return GeminiProvider()
    if cfg.provider == "anthropic":
        return AnthropicProvider()
    if cfg.provider == "openai":
        return OpenAICompatProvider()
    raise ValueError(f"unknown provider {cfg.provider!r}")


def build_judge(cfg: ModelConfig):
    """A judge scores an output 0–1 against a rubric. Same provider, cold."""
    provider = build_provider(cfg)
    judge_cfg = cfg.model_copy(update={"temperature": 0.0, "max_tokens": 16})

    def judge(output: str, rubric: str) -> float:
        prompt = (
            "Score the response against the criterion. Reply with a number "
            "between 0 and 1 and nothing else.\n\n"
            f"Criterion: {rubric}\n\nResponse:\n{output}\n\nScore:"
        )
        raw = provider.complete(None, prompt, judge_cfg, seed=0)
        match = re.search(r"\d*\.?\d+", raw)
        return max(0.0, min(1.0, float(match.group()))) if match else 0.0

    return judge
