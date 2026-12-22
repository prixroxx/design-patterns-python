"""What happened during an agent run, as small immutable records.

This is the *push* model: the subject sends observers everything they need in the event,
so nobody has to reach back into the agent and read its internals. Events are frozen
dataclasses, so an observer can keep one, log it or send it over the wire, and no other
observer can change it under its feet.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    """Base class. Subscribing to Event means "everything"."""

    run_id: str

    @property
    def kind(self) -> str:
        return type(self).__name__

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.kind, **asdict(self)}


@dataclass(frozen=True)
class RunStarted(Event):
    task: str
    model: str


@dataclass(frozen=True)
class StepStarted(Event):
    step: int


@dataclass(frozen=True)
class TokenStreamed(Event):
    step: int
    text: str


@dataclass(frozen=True)
class ModelUsage(Event):
    """One model call finished. Token counts are what the provider would bill."""

    step: int
    model: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ToolCalled(Event):
    step: int
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolReturned(Event):
    step: int
    tool: str
    result: str
    ok: bool = True


@dataclass(frozen=True)
class CostUpdated(Event):
    """Published by CostMeter, not by the agent: observers can be subjects too."""

    total_usd: float


@dataclass(frozen=True)
class RunFinished(Event):
    answer: str
    steps: int


@dataclass(frozen=True)
class RunCancelled(Event):
    reason: str
    steps: int


@dataclass(frozen=True)
class RunFailed(Event):
    error: str
    steps: int


# A run always ends with exactly one of these.
END_OF_RUN = (RunFinished, RunCancelled, RunFailed)
