"""The states. Each one is a small class that answers the five events a run can get:

    step()                      do the next piece of work
    approve(action_id)          a person says yes to the action the run is waiting on
    reject(action_id, reason)   a person says no, and why
    cancel(reason)              stop, whatever you're doing
    expire()                    nobody answered in time

State answers every event with IllegalTransition, apart from cancel, which is legal in every state
that's still alive. A concrete state overrides only the events that mean something in it, and moves
the run on by calling run.go(...) or run.finish(...). What a state needs to remember (the action it's
waiting on, how many tries it has had) lives on the state object, so it goes away when the state does.

    Working             the base for the two states that do work. Its step() checks the step budget and
                        counts the step, then calls work(): a small template method (part 8) inside a State.
    Planning            asks the planner what's next. Think stays here, a tool goes to Acting, a risky tool
                        goes to WaitingForHuman, Finish goes to Done.
    Acting(action)      calls the tool once. Fine: back to Planning. A timeout: Acting again, one try more,
                        up to the limit. Anything else: back to Planning, so the planner can decide.
    WaitingForHuman     holds one risky action. approve and reject must name it. step does nothing.
    Done(outcome)       terminal: completed, cancelled, failed or timed_out. Refuses everything.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .actions import Finish, Think, ToolCall
from .tools import ToolError, Transient

if TYPE_CHECKING:
    from .agent import AgentRun


class IllegalTransition(Exception):
    """An event the current state doesn't accept. A web handler would answer 409 Conflict."""


class State:
    name = "state"
    waits = False      # blocked on someone outside the run: run() stops here
    terminal = False   # nothing more can happen

    # ------------------------------------------------------------ the events: refused unless a state says otherwise

    def step(self, run: "AgentRun") -> None:
        self.refuse(run, "step")

    def approve(self, run: "AgentRun", action_id: str) -> None:
        self.refuse(run, "approve")

    def reject(self, run: "AgentRun", action_id: str, reason: str) -> None:
        self.refuse(run, "reject")

    def cancel(self, run: "AgentRun", reason: str) -> None:
        run.finish("cancelled", reason, "cancel", "cancelled")   # legal in every live state

    def expire(self, run: "AgentRun") -> None:
        self.refuse(run, "expire")

    # ------------------------------------------------------------ helpers

    def refuse(self, run: "AgentRun", event: str) -> None:
        raise IllegalTransition(f"{run.id}: can't {event} while {self.describe()}")

    def describe(self) -> str:
        return self.name

    def data(self) -> dict[str, Any]:
        """What this state carries, for a snapshot. Plain JSON types only."""
        return {}

    @classmethod
    def from_data(cls, data: dict[str, Any]) -> "State":
        return cls()

    def __repr__(self) -> str:
        return f"<{type(self).__name__}: {self.describe()}>"

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.data() == other.data()  # type: ignore[union-attr]


class Working(State):
    """A state that does work when stepped. The budget rule lives here once, for both of them."""

    def step(self, run: "AgentRun") -> None:
        if run.steps >= run.max_steps:
            run.finish("failed", f"step limit: {run.max_steps} steps and no answer", "step", "step limit")
            return
        run.steps += 1
        self.work(run)

    def work(self, run: "AgentRun") -> None:
        raise NotImplementedError


class Planning(Working):
    name = "planning"

    def work(self, run):
        action = run.planner.next(run.goal, tuple(run.history))
        if isinstance(action, Think):
            run.note(f"thought: {action.note}")
            run.go(Planning(), "step", "think")
        elif isinstance(action, Finish):
            run.finish("completed", action.answer, "step", "finish")
        elif isinstance(action, ToolCall):
            if action.tool in run.tools.risky:
                run.go(WaitingForHuman(action), "step", "risky tool")
            else:
                run.go(Acting(action), "step", "tool")
        else:
            raise TypeError(f"the planner returned {action!r}, which is not an action")


class Acting(Working):
    name = "acting"

    def __init__(self, action: ToolCall, attempt: int = 1) -> None:
        self.action = action
        self.attempt = attempt

    def work(self, run):
        a = self.action
        try:
            result = run.tools.call(a.tool, a.args, key=f"{run.id}:{a.id}")
        except Transient as e:
            if self.attempt <= run.max_retries:
                run.note(f"{a.tool} try {self.attempt} failed: {e}")
                run.go(Acting(a, self.attempt + 1), "step", "transient, retry")
            else:
                run.note(f"{a.tool} failed {self.attempt} times: {e}")
                run.go(Planning(), "step", "gave up")
        except ToolError as e:
            run.note(f"{a.tool} failed: {e}")
            run.go(Planning(), "step", "tool error")
        else:
            run.note(f"{a.tool}: {result}")
            run.go(Planning(), "step", "tool ok")

    def describe(self):
        return f"acting on {self.action.id} {self.action.show()}, try {self.attempt}"

    def data(self):
        return {"action": _action(self.action), "attempt": self.attempt}

    @classmethod
    def from_data(cls, data):
        return cls(ToolCall(**data["action"]), data["attempt"])


class WaitingForHuman(State):
    name = "waiting"
    waits = True

    def __init__(self, action: ToolCall) -> None:
        self.action = action

    def step(self, run):
        pass  # nothing to do until a person answers; a worker loop can step every run safely

    def approve(self, run, action_id):
        self._check(run, "approve", action_id)
        run.note(f"a person approved {self.action.show()}")
        run.go(Acting(self.action), "approve", "approved")

    def reject(self, run, action_id, reason):
        self._check(run, "reject", action_id)
        run.note(f"a person said no to {self.action.show()}: {reason}")
        run.go(Planning(), "reject", "rejected")

    def expire(self, run):
        run.finish("timed_out", f"nobody answered about {self.action.id}", "expire", "expired")

    def _check(self, run, event, action_id):
        if action_id != self.action.id:
            raise IllegalTransition(f"{run.id}: can't {event} {action_id}; waiting on {self.action.id}")

    def describe(self):
        return f"waiting for a yes on {self.action.id} {self.action.show()}"

    def data(self):
        return {"action": _action(self.action)}

    @classmethod
    def from_data(cls, data):
        return cls(ToolCall(**data["action"]))


class Done(State):
    name = "done"
    terminal = True
    OUTCOMES = ("completed", "cancelled", "failed", "timed_out")

    def __init__(self, outcome: str, detail: str = "") -> None:
        if outcome not in self.OUTCOMES:
            raise ValueError(f"outcome must be one of {self.OUTCOMES}, not {outcome!r}")
        self.outcome = outcome
        self.detail = detail

    def cancel(self, run, reason):
        self.refuse(run, "cancel")

    def describe(self):
        return f"done ({self.outcome})"

    def data(self):
        return {"outcome": self.outcome, "detail": self.detail}

    @classmethod
    def from_data(cls, data):
        return cls(data["outcome"], data["detail"])


STATES: dict[str, type[State]] = {s.name: s for s in (Planning, Acting, WaitingForHuman, Done)}
EVENTS = ("step", "approve", "reject", "cancel", "expire")


def _action(a: ToolCall) -> dict[str, Any]:
    return {"id": a.id, "tool": a.tool, "args": dict(a.args)}
