"""Proxies the Python way, and the trap in the clever one.

`Lazy` forwards any attribute to an object it makes on first use, with `__getattr__`, so it can
stand in for anything without listing its methods. That is handy and has one sharp edge:
Python looks up special methods (len(), iteration, `in`, `+`, `with`) on the type, not the
instance, so `__getattr__` never sees them. A `Lazy` list works for `.append` and fails for `len`.

The standard library already ships proxies: `weakref.proxy` (stands in for an object without
keeping it alive), `types.MappingProxyType` (a read-only view of a dict, a protection proxy), and
`functools.cached_property` (a lazy attribute: the smallest virtual proxy there is).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Any


class Lazy:
    """A generic virtual proxy: makes the real object on first attribute access, then forwards."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        object.__setattr__(self, "_factory", factory)  # plain assignment would go through __setattr__ below
        object.__setattr__(self, "_real", None)

    def _get(self) -> Any:
        if self._real is None:
            object.__setattr__(self, "_real", self._factory())
        return self._real

    def __getattr__(self, name: str) -> Any:
        # only called for names not found the normal way, so _factory and _real never come here
        return getattr(self._get(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._get(), name, value)


class Settings:
    """A lazy attribute with cached_property: read the file the first time someone asks, then keep it."""

    def __init__(self, read: Callable[[], dict]) -> None:
        self._read = read
        self.reads = 0

    @cached_property
    def values(self) -> dict:
        self.reads += 1
        return self._read()
