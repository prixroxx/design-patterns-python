"""What a planner can ask for, and a scripted planner that stands in for the model.

    Think       "let me think": a note, no tool call. Costs a model call, changes nothing.
    ToolCall    call a tool with these arguments. It has an id, so an approval can name it.
    Finish      done: here's the answer.
    Planner     the protocol: given the goal and what's happened so far, what next?
    Scripted    replies from a list, or from functions of the history, and counts its calls
    FromHistory works out the next step from the history alone, as a model does, so a run restored
                in a new process can carry on with a new one

The planner never sees the state machine. It's asked "what next?" only while the run is planning, and
whatever it says, the current state decides what that means.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, Union


@dataclass(frozen=True)
class Think:
    note: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def show(self) -> str:
        a = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.tool}({a})"


@dataclass(frozen=True)
class Finish:
    answer: str


Action = Union[Think, ToolCall, Finish]


class Planner(Protocol):
    def next(self, goal: str, history: Sequence[str]) -> Action: ...


class Scripted:
    """Answers from a script, one item per call. An item is an Action, or a function of the history
    that returns one (so a step can depend on what a tool or a person said). Past the end: Finish."""

    def __init__(self, script: Sequence[Action | Callable[[Sequence[str]], Action]]) -> None:
        self.script = list(script)
        self.calls = 0

    def next(self, goal: str, history: Sequence[str]) -> Action:
        self.calls += 1
        if not self.script:
            return Finish("nothing left to do")
        item = self.script.pop(0)
        return item(history) if callable(item) else item


class FromHistory:
    """A planner with nothing in it but a rule: `decide(goal, history) -> Action`. Keeps no memory
    between calls, so it doesn't matter which process, or which copy of it, is asked."""

    def __init__(self, decide: Callable[[str, Sequence[str]], Action]) -> None:
        self.decide = decide
        self.calls = 0

    def next(self, goal: str, history: Sequence[str]) -> Action:
        self.calls += 1
        return self.decide(goal, history)


def thinker(n: int) -> Scripted:
    """A planner that thinks `n` times before it answers: the model that keeps saying "let me check"."""
    return Scripted([Think(f"let me check that again ({i + 1})") for i in range(n)] + [Finish("all checked")])
