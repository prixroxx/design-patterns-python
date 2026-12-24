"""The pieces every node in the tree shares: what it says about itself, what it costs, and the context it runs in.

    Spec       what a parent (or a model) sees of a child: a name, a description, the arguments it takes
    Usage      what a run cost: model calls, tool calls, tokens, dollars. Usages add up.
    Result     a node's answer and the Usage of everything under it (its subtree), not just its own
    Budget     limits for one run of the whole tree: dollars, depth, steps per agent
    Context    where a node is running (its path from the root) plus the run-wide ledger and trace
    Component  the interface that tools and agents both implement, so a parent can't tell them apart

Each node charges the ledger for its own work only, and returns the usage of its whole subtree in its
Result. So the root's Result.usage and the ledger agree, and nothing is counted twice.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator


@dataclass(frozen=True)
class Spec:
    """A node as its parent sees it. For a tool or for a whole team of agents, it's the same shape."""

    name: str
    description: str
    params: tuple[str, ...]

    def line(self) -> str:
        return f"{self.name}({', '.join(self.params)}): {self.description}"


@dataclass(frozen=True)
class Usage:
    model_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
    usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.model_calls + other.model_calls, self.tool_calls + other.tool_calls,
                     self.tokens + other.tokens, round(self.usd + other.usd, 6))

    def __str__(self) -> str:
        return f"{self.model_calls} model + {self.tool_calls} tool calls, {self.tokens} tokens, ${self.usd:.4f}"


@dataclass(frozen=True)
class Result:
    output: str
    usage: Usage = Usage()


class TreeError(Exception):
    """Something went wrong in the tree. `path` says where, from the root down."""

    def __init__(self, message: str, path: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.path = path

    def where(self) -> str:
        return "/".join(self.path)


class BudgetExceeded(TreeError):
    pass


class TooDeep(TreeError):
    pass


class TooManySteps(TreeError):
    pass


class CycleError(TreeError):
    pass


@dataclass(frozen=True)
class Budget:
    max_usd: float = 1.0
    max_depth: int = 6
    max_steps: int = 8


@dataclass(frozen=True)
class Event:
    """One line of the run's trace. `what` is 'enter', 'exit' or 'error'."""

    what: str
    path: tuple[str, ...]
    kind: str
    detail: object = None


@dataclass
class Ledger:
    """Shared by every node in one run: what has been spent so far, and the trace."""

    budget: Budget
    spent: Usage = Usage()
    events: list[Event] = field(default_factory=list)


@dataclass(frozen=True)
class Context:
    """Where a node runs. Passed down, never up: a child gets `ctx.child(name)`, one level deeper."""

    ledger: Ledger
    path: tuple[str, ...]

    @classmethod
    def root(cls, name: str, budget: Budget | None = None) -> Context:
        return cls(Ledger(budget or Budget()), (name,))

    @property
    def depth(self) -> int:
        return len(self.path) - 1

    @property
    def budget(self) -> Budget:
        return self.ledger.budget

    def child(self, name: str) -> Context:
        ctx = Context(self.ledger, self.path + (name,))
        if ctx.depth > self.budget.max_depth:
            raise TooDeep(f"deeper than {self.budget.max_depth} levels", ctx.path)
        return ctx

    def charge(self, usage: Usage) -> None:
        """Called by a node before it does its own work. The limit is for the whole run, wherever the
        money went, so a tool four levels down can stop the root. Refused work is not recorded as spent."""
        after = self.ledger.spent + usage
        if after.usd > self.budget.max_usd:
            raise BudgetExceeded(f"would spend ${after.usd:.4f} of ${self.budget.max_usd:.4f}", self.path)
        self.ledger.spent = after

    def record(self, what: str, kind: str, detail: object = None) -> None:
        self.ledger.events.append(Event(what, self.path, kind, detail))


class Component(ABC):
    """The one interface. A tool is a leaf; an agent is a composite of tools and other agents.

    The parent only ever calls `spec()` and `invoke()`, so it never asks which one it has.
    `children()` is here too, returning () for a leaf, so that walking the tree needs no isinstance.
    Adding and removing children is not here: only composites can do that (the "safe" design).
    """

    name: str
    description: str
    kind = "component"

    @abstractmethod
    def spec(self) -> Spec: ...

    @abstractmethod
    def run(self, args: dict, ctx: Context) -> Result: ...

    def children(self) -> tuple[Component, ...]:
        return ()

    def invoke(self, args: dict, ctx: Context) -> Result:
        """What a parent calls. Records the visit in the trace, then runs the node."""
        ctx.record("enter", self.kind, dict(args))
        try:
            result = self.run(args, ctx)
        except TreeError as err:
            ctx.record("error", self.kind, err)
            raise
        ctx.record("exit", self.kind, result)
        return result

    def walk(self, depth: int = 0) -> Iterator[tuple[int, Component]]:
        """Every node under this one, depth first, with its depth. Defined once, works for every kind."""
        yield depth, self
        for child in self.children():
            yield from child.walk(depth + 1)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


def run_tree(root: Component, args: dict, budget: Budget | None = None) -> tuple[Result, Ledger]:
    """Client code: run a whole tree from its root, as one call."""
    ctx = Context.root(root.name, budget)
    return root.invoke(args, ctx), ctx.ledger
