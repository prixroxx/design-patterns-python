"""Lifespan-scoped clients: open them inside the event loop that will use them, close them when it ends.

An async client holds connections that belong to one event loop. Made as a singleton, it outlives
the loop it was made in: the second asyncio.run(), or the second test with a fresh loop, gets
"Event loop is closed". The fix is to give it the loop's lifetime. This is FastAPI's `lifespan`
shape, written with nothing but contextlib:

    @asynccontextmanager
    async def lifespan(app):
        ... open clients ...
        yield state
        ... close them ...
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator

from .provider import Provider
from .scope import current, request_scope


class AsyncModelClient:
    """An async client for one key. It must be made inside a running loop, and says so if it's
    used from another one, instead of failing somewhere deep inside."""

    def __init__(self, provider: Provider, api_key: str) -> None:
        self._loop = asyncio.get_running_loop()  # RuntimeError outside a loop: on purpose
        self.provider, self.api_key = provider, api_key
        self.closed = False
        provider.connect(api_key)

    async def complete(self, prompt: str) -> str:
        if self.closed:
            raise RuntimeError("client is closed: it belonged to a lifespan that has ended")
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("client belongs to another event loop: open one per loop, in the lifespan")
        reply = self._loop.create_future()
        self._loop.call_soon(reply.set_result, self.provider.complete(self.api_key, prompt))
        return await reply

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class State:
    """What the lifespan hands to request handlers: the app's state, for this loop only."""

    provider: Provider
    clients: dict[str, AsyncModelClient] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def client(self, tenant: str) -> AsyncModelClient:
        async with self.lock:
            if tenant not in self.clients:
                self.clients[tenant] = AsyncModelClient(self.provider, self.provider.key_for(tenant))
            return self.clients[tenant]


@asynccontextmanager
async def lifespan(provider: Provider) -> AsyncIterator[State]:
    state = State(provider)
    try:
        yield state
    finally:
        for c in state.clients.values():
            await c.aclose()


async def handle(state: State, question: str, tenant: str, request_id: str) -> str:
    """A request handler. The tenant comes in once, at the edge, and lives in a contextvar from there."""
    with request_scope(tenant, request_id):
        return await answer(state, question)


async def answer(state: State, question: str) -> str:
    req = current()  # three calls deep, and no tenant argument threaded through
    client = await state.client(req.tenant)
    return await client.complete(question)


async def serve(provider: Provider, requests: list[tuple[str, str]]) -> tuple[list[str], State]:
    async with lifespan(provider) as state:
        replies = await asyncio.gather(*(handle(state, q, t, f"r{i}") for i, (q, t) in enumerate(requests)))
    return list(replies), state


def run_server(provider: Provider, requests: list[tuple[str, str]]) -> tuple[list[str], State]:
    """One 'server run': a fresh event loop, a lifespan, the requests, and everything closed after."""
    return asyncio.run(serve(provider, requests))
