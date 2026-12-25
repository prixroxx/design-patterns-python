"""Per-request scope with contextvars: the "current request" without a global.

A module global for the current tenant works in a script and breaks the moment two requests are
in flight, because they share it. A ContextVar is per context: every asyncio task runs in its own
copy, so one request can't see another's value, however their awaits interleave.
"""
from __future__ import annotations

import asyncio
import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class Request:
    tenant: str
    request_id: str


_current: contextvars.ContextVar[Request] = contextvars.ContextVar("current_request")


@contextmanager
def request_scope(tenant: str, request_id: str) -> Iterator[Request]:
    """Set the current request for everything called inside the block, and put the old one back after."""
    token = _current.set(Request(tenant, request_id))
    try:
        yield _current.get()
    finally:
        _current.reset(token)


def current() -> Request:
    try:
        return _current.get()
    except LookupError:
        raise RuntimeError("no request in scope: call this inside request_scope()") from None


# ---------------------------------------------------------------- the global version, for comparison

class CurrentRequest:
    """What people write first: a process-wide "current request". Fine for one request at a time."""

    tenant: str | None = None


async def handle_with_global(tenant: str, delay: float) -> str:
    CurrentRequest.tenant = tenant
    await asyncio.sleep(delay)  # the model call: other requests run meanwhile
    return f"{tenant} saw {CurrentRequest.tenant}"


async def handle_with_contextvar(tenant: str, delay: float) -> str:
    with request_scope(tenant, f"req-{tenant}"):
        await asyncio.sleep(delay)
        return f"{tenant} saw {current().tenant}"


async def three_at_once(handler) -> list[str]:
    """Three shops' requests in flight at once; the first one's model call is slowest."""
    return await asyncio.gather(handler("layerbylayer", 0.03), handler("brightbricks", 0.02), handler("tinkertots", 0.01))
