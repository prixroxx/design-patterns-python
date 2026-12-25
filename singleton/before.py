"""The assistant we start from: a multi-tenant support bot built on singletons.

Each one is written the way you'll find it in a real codebase, and each looked fine in review:

    Settings         a metaclass singleton that reads the environment the first time anyone asks
    LLMClient        a __new__ singleton around the model client, made lazily on first use
    ModelCache       a class-level dict of loaded models, shared by every instance
    get_pool()       a lazily made module global: the vector database's connection pool
    AsyncLLMClient   an @singleton async client, for the streaming endpoint

and `answer()` uses all of them without saying so in its signature. The tests in
tests/test_singleton.py pin down five bugs:

    1. LLMClient(key) ignores the key after the first call: one shop's questions are billed to another's key.
    2. The lazy check isn't thread-safe: a burst at start-up makes several clients and leaks all but one.
    3. State leaks between tests: Settings never sees a changed environment, and a fake model put in
       ModelCache by one test answers the next one. Results depend on test order.
    4. After a fork, get_pool() in the child returns the parent's pool, with the parent's sockets.
    5. AsyncLLMClient stays bound to the first event loop: the second asyncio.run() fails with
       "Event loop is closed".
"""
from __future__ import annotations

import asyncio
import os
import threading
from typing import Any

from .provider import ConnectionPool, Embedder, ModelClient, Provider

PROVIDER = Provider()  # the real one, made at import; tests have to monkeypatch it to change it


class Singleton(type):
    _instances: dict[type, Any] = {}

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class Settings(metaclass=Singleton):
    """Read once, the first time anyone asks, and never again."""

    def __init__(self) -> None:
        self.model = os.environ.get("ASSISTANT_MODEL", "small-v1")
        self.max_tokens = int(os.environ.get("ASSISTANT_MAX_TOKENS", "256"))


class LLMClient:
    """One model client for the whole app, made on first use."""

    _instance: LLMClient | None = None

    def __new__(cls, api_key: str) -> LLMClient:
        if cls._instance is None:  # bug 2: two threads can both see None here
            inst = super().__new__(cls)
            inst.client = ModelClient(PROVIDER, api_key)  # slow: a connection pool and a warm-up call
            cls._instance = inst
        return cls._instance  # bug 1: from the second call on, api_key is ignored

    def complete(self, prompt: str) -> str:
        return self.client.complete(prompt)


class ModelCache:
    """Loaded models, shared by every ModelCache(), for the life of the process."""

    _models: dict[str, Any] = {}

    def get(self, name: str) -> Any:
        if name not in self._models:
            self._models[name] = Embedder()
        return self._models[name]

    def put(self, name: str, model: Any) -> None:
        self._models[name] = model


_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    """The vector database's connections, opened on first use."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool()
    return _pool  # bug 4: in a forked child this is the parent's pool, sockets and all


def singleton(cls):
    instances = {}

    def get(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]
    get.instances = instances
    return get


@singleton
class AsyncLLMClient:
    """The streaming endpoint's client. Its connections live on an event loop, like httpx's and aiohttp's."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self.sent = 0

    async def complete(self, prompt: str) -> str:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()  # bug 5: remembered for ever
        reply = self._loop.create_future()
        self._loop.call_soon(reply.set_result, f"answer to {prompt!r}")  # the connection's reader runs on its own loop
        self.sent += 1
        return await reply


def answer(question: str, tenant: str) -> str:
    """The signature says a question and a tenant. It also needs settings, a client, a model and a pool."""
    settings = Settings()
    client = LLMClient(PROVIDER.key_for(tenant))
    ModelCache().get("embedder").embed(question)
    get_pool()
    return client.complete(f"[{settings.model}] {question}")


async def answer_stream(question: str) -> str:
    return await AsyncLLMClient().complete(question)


def reset_for_tests() -> None:
    """The function every singleton codebase grows, and every test file has to remember to call."""
    global _pool
    Singleton._instances.clear()
    LLMClient._instance = None
    ModelCache._models.clear()
    _pool = None
    AsyncLLMClient.instances.clear()


def pool_report() -> tuple[int, int, list[int]]:
    """For a child process: (the pid that opened the pool I got, my pid, its connection ids)."""
    pool = get_pool()
    return pool.pid, os.getpid(), list(pool.conns)


def race(n: int = 8, warmup: float = 0.05) -> tuple[int, int]:
    """n threads ask for LLMClient at the same moment after a deploy. Returns (clients the provider
    opened, distinct LLMClient objects the threads got back)."""
    global PROVIDER
    saved, PROVIDER = PROVIDER, Provider(warmup=warmup)
    LLMClient._instance = None
    gate = threading.Barrier(n)
    got = []

    def call() -> None:
        gate.wait()
        got.append(LLMClient(PROVIDER.key_for("layerbylayer")))

    threads = [threading.Thread(target=call) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    made = PROVIDER.clients
    PROVIDER = saved
    LLMClient._instance = None
    return made, len({id(g) for g in got})
