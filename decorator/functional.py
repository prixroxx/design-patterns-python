"""Python's @decorator syntax, next to the Decorator pattern.

`@retry(attempts=3)` above a def is shorthand for `ask = retry(attempts=3)(ask)`: it replaces
the function with a wrapper, once, when the module is imported. That *is* the decorator
pattern, applied to a function instead of an object, and it's the right tool when every
caller should get the behaviour. What it can't do is give one caller a retrying `ask` and
another a plain one, or change the stack at runtime from config. For that, wrap at runtime
with `wrap()`, or use the object decorators in decorators.py.

And some things spelled with @ aren't the pattern at all: @dataclass, @property and
@functools.total_ordering change a class or make a descriptor; nothing wraps anything.
"""
from __future__ import annotations

import functools
import time
from typing import Callable, TypeVar

from .llm import LLMClient, Request, TransientError

F = TypeVar("F", bound=Callable)


def retry(attempts: int = 3, retry_on: tuple[type[BaseException], ...] = (TransientError,),
          base_delay: float = 0.5, sleep: Callable[[float], None] = time.sleep) -> Callable[[F], F]:
    """A decorator factory: `retry(...)` returns the decorator, which takes the function."""

    def decorate(fn: F) -> F:
        @functools.wraps(fn)  # keep the name, docstring and signature; also sets __wrapped__
        def wrapper(*args, **kwargs):
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except retry_on:
                    if attempt == attempts:
                        raise
                    sleep(base_delay * 2 ** (attempt - 1))

        return wrapper  # type: ignore[return-value]

    return decorate


def timed(fn: F) -> F:
    """A decorator with no options, so no factory: `@timed`, not `@timed()`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            wrapper.durations.append(time.perf_counter() - start)

    wrapper.durations = []  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def no_wraps(fn: F) -> F:
    """The same as `timed` without functools.wraps, to show what you lose."""

    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


@timed
@retry(attempts=3, base_delay=0.01)
def ask(llm: LLMClient, prompt: str) -> str:
    """Ask a question, retrying transient errors. Decorated at definition time, for every caller."""
    return llm.complete(Request(prompt)).text


def wrap(fn: F, *decorators: Callable[[F], F]) -> F:
    """Runtime stacking for functions: wrap(f, a, b) is a(b(f)), the same order as @a @b above a def."""
    for decorate in reversed(decorators):
        fn = decorate(fn)
    return fn
