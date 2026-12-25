"""What the singletons in this folder hold, as fakes, so the tests run fast and can say exactly
what happened: a model provider that bills by API key, the client for one key, and a pool of
connections that remembers which process opened it."""
from __future__ import annotations

import itertools
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

KEYS = {"layerbylayer": "sk-lbl-7f3a", "brightbricks": "sk-bb-22c9"}  # each shop brings its own key
_ids = itertools.count(1)


@dataclass
class Provider:
    """The model provider. It bills every request to the key it came with, and opening a client
    (TLS, a connection pool, a warm-up call) takes `warmup` real seconds, so threads can overlap."""

    keys: dict[str, str] = field(default_factory=lambda: dict(KEYS))
    warmup: float = 0.0
    clients: int = 0
    billed: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def key_for(self, tenant: str) -> str:
        return self.keys[tenant]

    def connect(self, api_key: str) -> None:
        if self.warmup:
            time.sleep(self.warmup)
        with self._lock:
            self.clients += 1

    def complete(self, api_key: str, prompt: str) -> str:
        with self._lock:
            self.billed[api_key] += 1
        return f"answer to {prompt!r}"


class ConnectionPool:
    """A few open connections. They belong to the process that opened them: after a fork, the
    child has copies of the same sockets, and two processes talking on one socket get each
    other's replies."""

    def __init__(self, size: int = 2) -> None:
        self.pid = os.getpid()
        self.conns = [next(_ids) for _ in range(size)]
        self.closed = False

    def owned_here(self) -> bool:
        return self.pid == os.getpid()

    def close(self) -> None:
        self.closed = True


class ModelClient:
    """A client for one API key. Making one opens a connection pool, which is the slow part."""

    def __init__(self, provider: Provider, api_key: str) -> None:
        provider.connect(api_key)
        self.provider, self.api_key = provider, api_key
        self.pool = ConnectionPool()

    def complete(self, prompt: str) -> str:
        return self.provider.complete(self.api_key, prompt)

    def close(self) -> None:
        self.pool.close()


class Embedder:
    """The real embedding model: slow to load, so people cache it. Here it just counts letters."""

    loads = 0

    def __init__(self) -> None:
        Embedder.loads += 1
        self.name = "real"

    def embed(self, text: str) -> list[float]:
        return [text.count(ch) / max(len(text), 1) for ch in "aeiou"]


class FakeEmbedder:
    """What a test puts in its place."""

    name = "fake"

    def embed(self, text: str) -> list[float]:
        return [0.0] * 5
