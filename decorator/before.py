"""Where we start: one client class that retries, caches and traces, all inside one method.

It works, mostly. Every new concern (rate limiting, a fallback model, redaction) means another
flag and another block in `complete`, and every flag combination is a code path nobody has
tested. It also has two bugs, which the characterisation tests in tests/test_decorator.py found:

1. The cache key is the prompt alone, so a request for another model or temperature gets
   whatever was cached first.
2. `except Exception` retries everything, including a BadRequest that will fail the same way
   every time, and sleeps between the attempts.

The other way people solve this is a subclass per combination, sketched at the bottom.
"""
from __future__ import annotations

import time
from dataclasses import replace

from .llm import Request, Response


class SmartClient:
    def __init__(
        self,
        inner,
        retries: int = 0,
        cache: bool = False,
        trace: list | None = None,
        sleep=time.sleep,
        clock=time.perf_counter,
    ) -> None:
        self.inner = inner
        self.retries, self.use_cache, self.trace = retries, cache, trace
        self.sleep, self.clock = sleep, clock
        self._cache: dict[str, Response] = {}

    def complete(self, request: Request) -> Response:
        start = self.clock()
        if self.use_cache and request.prompt in self._cache:          # bug 1: prompt-only key
            response = replace(self._cache[request.prompt], cached=True)
            if self.trace is not None:
                self.trace.append({"name": "llm.complete", "ms": 0, "cached": True})
            return response
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self.inner.complete(request)
                break
            except Exception:                                         # bug 2: retries everything
                if attempt > self.retries:
                    if self.trace is not None:
                        self.trace.append({"name": "llm.complete", "ms": (self.clock() - start) * 1000, "error": True})
                    raise
                self.sleep(0.5 * 2 ** (attempt - 1))
        if self.use_cache:
            self._cache[request.prompt] = response
        if self.trace is not None:
            self.trace.append({"name": "llm.complete", "ms": (self.clock() - start) * 1000, "attempts": attempt})
        return response


# The subclass version of the same idea. Three optional behaviours means 2**3 = 8 classes,
# and adding a fourth (rate limiting) doubles it to 16. Each class re-implements the parts it
# shares with its neighbours, or inherits from two of them and hopes the MRO agrees.
#
#   class RetryingClient(Client): ...
#   class CachingClient(Client): ...
#   class TracingClient(Client): ...
#   class RetryingCachingClient(RetryingClient, CachingClient): ...
#   class RetryingTracingClient(RetryingClient, TracingClient): ...
#   class CachingTracingClient(CachingClient, TracingClient): ...
#   class RetryingCachingTracingClient(RetryingClient, CachingClient, TracingClient): ...
#
# And the order the behaviours run in is decided by the MRO, not by you.
