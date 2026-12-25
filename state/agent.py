"""The context: AgentRun. It holds the current state and hands every event to it.

AgentRun doesn't know what any event means. It knows how to change state (go), how to end (finish),
who to tell (subscribers), and how to write itself down and come back (snapshot, restore), which is
what you need when a run waits a day for a person and the process restarts in between.

    Transition      one change of state: which event, from where, to where, and why
    AgentRun        the context. Events: step, approve, reject, cancel, expire. run() steps until the
                    run waits for a person or ends.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from .actions import Planner, ToolCall
from .states import STATES, Done, Planning, State, WaitingForHuman
from .tools import Toolbox


@dataclass(frozen=True)
class Transition:
    n: int
    source: str
    event: str
    target: str
    why: str

    def show(self) -> str:
        return f"{self.n:>2}  {self.source:<8} --{self.event}: {self.why}--> {self.target}"


class AgentRun:
    def __init__(self, goal: str, planner: Planner, tools: Toolbox, *, id: str = "run-1",
                 max_steps: int = 10, max_retries: int = 2) -> None:
        self.id = id
        self.goal = goal
        self.planner = planner
        self.tools = tools
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.state: State = Planning()
        self.steps = 0
        self.history: list[str] = []
        self.transitions: list[Transition] = []
        self._subscribers: list[Callable[[Transition, "AgentRun"], None]] = []

    # ------------------------------------------------------------ events: all of them go to the state

    def step(self) -> None:
        self.state.step(self)

    def approve(self, action_id: str) -> None:
        self.state.approve(self, action_id)

    def reject(self, action_id: str, reason: str) -> None:
        self.state.reject(self, action_id, reason)

    def cancel(self, reason: str = "cancelled") -> None:
        self.state.cancel(self, reason)

    def expire(self) -> None:
        self.state.expire(self)

    def run(self) -> str:
        """Step until the run waits for a person or ends. It always stops: every step that does work
        counts against max_steps, and a run out of steps is Done."""
        while not (self.state.waits or self.state.terminal):
            self.step()
        return self.state.name

    # ------------------------------------------------------------ what the states use

    def go(self, state: State, event: str, why: str) -> None:
        t = Transition(len(self.transitions) + 1, self.state.name, event, state.name, why)
        self.state = state
        self.transitions.append(t)
        for fn in list(self._subscribers):
            fn(t, self)

    def finish(self, outcome: str, detail: str, event: str, why: str) -> None:
        self.go(Done(outcome, detail), event, why)

    def note(self, line: str) -> None:
        self.history.append(line)

    # ------------------------------------------------------------ looking at it

    def subscribe(self, fn: Callable[[Transition, "AgentRun"], None]) -> Callable[[], None]:
        self._subscribers.append(fn)
        return lambda: self._subscribers.remove(fn)

    @property
    def outcome(self) -> str | None:
        return self.state.outcome if isinstance(self.state, Done) else None

    @property
    def answer(self) -> str | None:
        return self.state.detail if isinstance(self.state, Done) else None

    @property
    def waiting_on(self) -> ToolCall | None:
        return self.state.action if isinstance(self.state, WaitingForHuman) else None

    def path(self) -> list[str]:
        """The states this run has been in, in order, with repeats folded: planning, acting, ..."""
        out = ["planning"]
        for t in self.transitions:
            if t.target != out[-1]:
                out.append(t.target)
        return out

    # ------------------------------------------------------------ writing it down, and coming back

    def snapshot(self) -> dict[str, Any]:
        """Everything but the planner and the tools, which are code. JSON-safe."""
        return {"id": self.id, "goal": self.goal, "max_steps": self.max_steps, "max_retries": self.max_retries,
                "steps": self.steps, "history": list(self.history),
                "transitions": [asdict(t) for t in self.transitions],
                "state": {"name": self.state.name, **self.state.data()}}

    @classmethod
    def restore(cls, snap: dict[str, Any], planner: Planner, tools: Toolbox) -> "AgentRun":
        data = dict(snap["state"])
        name = data.pop("name")
        if name not in STATES:
            raise ValueError(f"unknown state {name!r} in snapshot")
        run = cls(snap["goal"], planner, tools, id=snap["id"], max_steps=snap["max_steps"], max_retries=snap["max_retries"])
        run.state = STATES[name].from_data(data)
        run.steps = snap["steps"]
        run.history = list(snap["history"])
        run.transitions = [Transition(**t) for t in snap["transitions"]]
        return run
