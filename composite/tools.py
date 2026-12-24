"""The leaf: a tool. It does one thing, has no children, and charges for its own call.

`Tool` wraps any plain function. Its Spec comes from the function itself (name, docstring, parameters),
which is roughly what every agent framework does when you hand it a Python function.
"""
from __future__ import annotations

import inspect
from typing import Callable

from .parts import Component, Context, Result, Spec, Usage


class Tool(Component):
    kind = "tool"

    def __init__(self, fn: Callable[..., object], *, name: str | None = None,
                 description: str | None = None, usd: float = 0.0) -> None:
        self.fn = fn
        self.name = name or fn.__name__
        self.description = description or (inspect.getdoc(fn) or "").split("\n")[0]
        self.params = tuple(inspect.signature(fn).parameters)
        self.usd = usd

    def spec(self) -> Spec:
        return Spec(self.name, self.description, self.params)

    def run(self, args: dict, ctx: Context) -> Result:
        unknown = set(args) - set(self.params)
        if unknown:
            # A model asked for an argument this tool doesn't have. Say so; don't crash the tree.
            return Result(f"error: {self.name} has no argument {sorted(unknown)[0]!r}")
        own = Usage(tool_calls=1, usd=self.usd)
        ctx.charge(own)
        return Result(str(self.fn(**args)), own)


def tool(fn: Callable[..., object] | None = None, *, usd: float = 0.0, name: str | None = None):
    """`@tool` or `@tool(usd=0.002)`: turn a function into a leaf."""
    def wrap(f: Callable[..., object]) -> Tool:
        return Tool(f, usd=usd, name=name)
    return wrap(fn) if fn is not None else wrap
