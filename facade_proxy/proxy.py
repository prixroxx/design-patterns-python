"""The proxy: something that looks exactly like a Model, and decides when, whether and how often
the real one is used.

ModelProxy does two proxy jobs at once:
  * a virtual proxy: it holds a factory, not a model, and makes the real model on the first call
    (so importing, starting up or health-checking the app never pays the two-second setup);
  * a protection proxy: every call takes a token from a TokenBucket first, so the whole process,
    however many callers it has, stays under the provider's rate limit.

Callers can't tell it from a model, which is the point: the facade in facade.py takes a Model and
is given this.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

from .parts import Model
from .provider import FakeClock


class RateLimited(Exception):
    """Raised by the proxy, before the provider is asked, when waiting isn't allowed or would take too long."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"rate limited by the proxy: retry after {retry_after:.2f}s")
        self.retry_after = retry_after


class TokenBucket:
    """`burst` tokens to start, refilled at `rate` per second, never above `burst`.
    In any one second it lets through at most burst + rate requests, so size it with that sum."""

    def __init__(self, rate: float, burst: int, clock: FakeClock) -> None:
        if rate <= 0 or burst < 1:
            raise ValueError("rate must be positive and burst at least 1")
        self.rate, self.burst, self.clock = rate, burst, clock
        self.tokens = float(burst)
        self.at = clock.now()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self.clock.now()
        self.tokens = min(self.burst, self.tokens + (now - self.at) * self.rate)
        self.at = now

    def try_take(self) -> float:
        """Take a token and return 0.0, or take nothing and return the seconds until one is free."""
        with self._lock:
            self._refill()
            if self.tokens >= 1.0 - 1e-9:
                self.tokens -= 1.0
                return 0.0
            return (1.0 - self.tokens) / self.rate

    def worst_second(self) -> float:
        return self.burst + self.rate


class ModelProxy:
    """Stands in for a Model: same `complete`, plus `loaded` and `close` for the app's lifecycle."""

    def __init__(self, factory: Callable[[], Model], *, clock: FakeClock, limiter: TokenBucket | None = None,
                 on_limit: str = "wait", max_wait: float = 10.0) -> None:
        if on_limit not in ("wait", "raise"):
            raise ValueError("on_limit is 'wait' or 'raise'")
        self._factory = factory
        self._real: Model | None = None
        self._lock = threading.Lock()
        self.clock, self.limiter, self.on_limit, self.max_wait = clock, limiter, on_limit, max_wait
        self.loads = 0
        self.calls = 0
        self.waited = 0.0  # total seconds callers spent waiting for a token
        self.rejected = 0

    @property
    def loaded(self) -> bool:
        return self._real is not None

    def _subject(self) -> Model:
        """Make the real model once, even if several threads ask for it at the same moment."""
        real = self._real
        if real is None:
            with self._lock:
                if self._real is None:  # checked again: another thread may have made it while we waited
                    self._real = self._factory()
                    self.loads += 1
                real = self._real
        return real

    def _admit(self) -> None:
        if self.limiter is None:
            return
        waited = 0.0
        while (wait := self.limiter.try_take()) > 0:
            if self.on_limit == "raise" or waited + wait > self.max_wait:
                self.rejected += 1
                raise RateLimited(wait)
            self.clock.sleep(wait)
            waited += wait
        self.waited += waited

    def complete(self, prompt: str) -> str:
        real = self._subject()  # load first, then take a token just before sending,
        self._admit()  # so the bucket counts requests at the moment the provider sees them
        self.calls += 1
        return real.complete(prompt)

    def close(self) -> None:
        """Drop the real model (on shutdown, or to pick up new credentials). The next call makes a new one."""
        with self._lock:
            self._real = None
