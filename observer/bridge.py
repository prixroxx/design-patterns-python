"""AsyncBridge: from a synchronous bus to an asyncio consumer, such as a Server-Sent Events
or WebSocket handler that streams the run to a browser.

The agent publishes on its own thread. The bridge is an ordinary observer on that thread; it
hands each event to the event loop with call_soon_threadsafe and returns at once, so a slow
browser can never slow the agent down. The buffer is bounded. When it's full, token events
are dropped (the UI can live without a few words; RunFinished carries the full answer) but
lifecycle events never are.
"""
from __future__ import annotations

import asyncio
from collections import deque
from typing import AsyncIterator

from .events import END_OF_RUN, Event, TokenStreamed


class AsyncBridge:
    def __init__(self, loop: asyncio.AbstractEventLoop, maxsize: int = 256) -> None:
        self._loop, self.maxsize = loop, maxsize
        self._buf: deque[Event] = deque()
        self._ready = asyncio.Event()
        self.dropped = 0

    def __call__(self, event: Event) -> None:  # runs on the agent's thread
        self._loop.call_soon_threadsafe(self._put, event)

    def _put(self, event: Event) -> None:  # runs on the event loop
        if len(self._buf) >= self.maxsize and isinstance(event, TokenStreamed):
            self.dropped += 1
            return
        self._buf.append(event)
        self._ready.set()

    async def events(self) -> AsyncIterator[Event]:
        """Yield events until the run ends. One consumer per bridge."""
        while True:
            while not self._buf:
                self._ready.clear()
                await self._ready.wait()
            event = self._buf.popleft()
            yield event
            if isinstance(event, END_OF_RUN):
                return
