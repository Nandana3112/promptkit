"""Response cache.

Re-running a suite after an unrelated change should cost nothing. The key
covers everything that can change an output — provider, model, temperature,
max tokens, the fully rendered prompt, the system prompt and the repeat index —
so a cache hit is genuinely the same call and not an approximation of one.

The repeat index is part of the key on purpose: repeat 3 of a case is a
different sample from repeat 1, and collapsing them would quietly destroy the
variance the statistics depend on.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

from .models import ModelConfig

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key        TEXT PRIMARY KEY,
    text       TEXT NOT NULL,
    latency_s  REAL NOT NULL,
    created_at REAL NOT NULL
);
"""


def cache_key(system: str | None, prompt: str, cfg: ModelConfig, repeat: int) -> str:
    blob = "\x00".join(
        [
            cfg.provider,
            cfg.name,
            f"{cfg.temperature:.4f}",
            str(cfg.max_tokens),
            system or "",
            prompt,
            str(repeat),
        ]
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, path: str | Path = ".promptkit/cache.db", enabled: bool = True):
        self.enabled = enabled
        self.path = Path(path)
        # The runner executes cases on a thread pool, so every statement goes
        # through one lock. sqlite3 connections are not safe to share across
        # threads otherwise, and the failure mode is a bare InterfaceError
        # rather than anything that points at concurrency.
        self._lock = threading.Lock()
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.execute(_SCHEMA)
            self._conn.commit()
        else:
            self._conn = None

    def get(self, key: str) -> tuple[str, float] | None:
        if not self._conn:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT text, latency_s FROM responses WHERE key = ?", (key,)
            ).fetchone()
        return (row[0], row[1]) if row else None

    def put(self, key: str, text: str, latency_s: float) -> None:
        if not self._conn:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?)",
                (key, text, latency_s, time.time()),
            )
            self._conn.commit()

    def clear(self) -> None:
        if not self._conn:
            return
        with self._lock:
            self._conn.execute("DELETE FROM responses")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None
