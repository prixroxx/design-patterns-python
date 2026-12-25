"""The module is Python's own singleton, so let it be one.

`import singleton.factories` runs this file once per process; every later import gets the same
module object from sys.modules. A module-level function with functools.cache on it is therefore a
singleton with none of the ceremony: one value, one way in, and `cache_clear()` for tests.

Two cautions, both tested:

* functools.cache (and lru_cache) is safe to call from many threads, but it doesn't hold a lock
  while your function runs. Two threads that miss at the same moment both call it. For a cheap,
  pure factory that's fine. For one that opens connections, use `once` below.
* A cached factory with arguments is a registry, not a singleton: one value per distinct argument.
  That's often what you actually wanted (one client per tenant), but say so in its name.
"""
from __future__ import annotations

import functools
import os
import threading
from typing import Callable, Generic, TypeVar

from .provider import Embedder
from .settings import Settings

T = TypeVar("T")


@functools.cache
def get_settings() -> Settings:
    """Read the environment the first time it's asked for. Tests call get_settings.cache_clear(),
    or better, never call this at all and pass Settings to what needs it."""
    return Settings.from_env(os.environ)


@functools.cache
def cached_embedder() -> Embedder:
    """Convenient, and a trap if the first calls race: see the tests."""
    return Embedder()


class once(Generic[T]):
    """Make a value on first use, exactly once, even if threads race for it. `reset()` for tests
    and for credential rotation. A decorator for a function with no arguments."""

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._done = False
        self._value: T | None = None
        functools.update_wrapper(self, factory)

    def __call__(self) -> T:
        if not self._done:  # fast path once it's made: no lock
            with self._lock:
                if not self._done:
                    self._value = self._factory()
                    self._done = True
        return self._value  # type: ignore[return-value]

    @property
    def made(self) -> bool:
        return self._done

    def reset(self) -> None:
        with self._lock:
            self._done, self._value = False, None


@once
def shared_embedder() -> Embedder:
    return Embedder()
