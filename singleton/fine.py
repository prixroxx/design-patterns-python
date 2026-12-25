"""The single instances that are fine, and how to keep them honest.

A true single instance is right when the thing it stands for really is one per process, and it
holds no per-tenant, per-request or per-loop state. Three that pass:

* logging.getLogger(name): the stdlib keeps one logger per name for the whole process. Configure
  logging once, in main; let every module ask for its logger by name.
* A sentinel: a value that means "not given", distinct from None. An Enum member is the tidy way,
  because it pickles, has a readable repr, and type checkers understand it.
* A process-wide budget for a limit that really is per process. It has to be thread-safe, and it
  has to notice a fork, or the child inherits the parent's count.

And `PerProcess`, for when one per process is what you want but the process might fork.
"""
from __future__ import annotations

import enum
import logging
import os
import threading
import weakref
from typing import Any, Callable, Generic, Mapping, TypeVar

T = TypeVar("T")

log = logging.getLogger("assistant")


class _Missing(enum.Enum):
    MISSING = enum.auto()

    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing.MISSING


def setting(env: Mapping[str, str], key: str, default: Any = MISSING) -> Any:
    """None is a perfectly good value for a setting, so "not given" needs its own sentinel."""
    if key in env:
        return env[key]
    if default is MISSING:
        raise KeyError(f"{key} is not set and has no default")
    return default


def _after_fork_in_child(obj: object, method: str) -> None:
    """Call obj.method() in a forked child, without keeping obj alive just for that."""
    if not hasattr(os, "register_at_fork"):
        return
    ref = weakref.ref(obj)

    def hook() -> None:
        target = ref()
        if target is not None:
            getattr(target, method)()
    os.register_at_fork(after_in_child=hook)


class RateBudget:
    """Model calls allowed per window, for this whole process. One per process on purpose: the
    provider gave this process a share of the limit, and every thread in it spends from the same
    share. A forked child starts with a fresh count and a fresh lock."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self.pid = os.getpid()
        self._lock = threading.Lock()
        _after_fork_in_child(self, "_reset_in_child")

    def take(self) -> bool:
        with self._lock:
            if self.used >= self.limit:
                return False
            self.used += 1
            return True

    def new_window(self) -> None:
        with self._lock:
            self.used = 0

    def _reset_in_child(self) -> None:
        self._lock = threading.Lock()  # the parent's lock may have been held by a thread that isn't here
        self.used = 0
        self.pid = os.getpid()


BUDGET = RateBudget(limit=600)  # a module-level instance, documented as one per process


class PerProcess(Generic[T]):
    """A value made on first use, once per process. After a fork the child makes its own instead
    of using the parent's (its sockets, its threads, its locks)."""

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._pid: int | None = None
        self._value: T | None = None
        _after_fork_in_child(self, "_forget")

    def get(self) -> T:
        if self._pid != os.getpid():
            with self._lock:
                if self._pid != os.getpid():
                    self._value = self._factory()
                    self._pid = os.getpid()
        return self._value  # type: ignore[return-value]

    def _forget(self) -> None:
        self._lock = threading.Lock()
        self._pid, self._value = None, None
