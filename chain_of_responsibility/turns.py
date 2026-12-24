"""What travels down the chain, and what comes back.

    Turn       one user message on its way to the model. Frozen: a guard that changes it makes a new one.
    Action     what the chain decided: allow it, block it, or hand it to a person
    Decision   the verdict, who gave it, why, and every guard the turn went through
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Action(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    ESCALATE = "escalate"  # not a refusal: a person takes it from here


@dataclass(frozen=True)
class Turn:
    text: str
    user: str = "anon"
    notes: tuple[str, ...] = ()  # what guards did on the way ("pii: phone"), for the audit trail

    def noted(self, note: str) -> Turn:
        return replace(self, notes=self.notes + (note,))

    def rewritten(self, text: str, note: str) -> Turn:
        return replace(self, text=text, notes=self.notes + (note,))


@dataclass(frozen=True)
class Decision:
    action: Action
    turn: Turn  # the turn as the deciding guard saw it: rewritten text and notes included
    by: str  # the guard that decided, or "end of chain" when nobody objected
    reason: str = ""
    trail: tuple[str, ...] = ()  # every guard the turn reached, in order

    @property
    def allowed(self) -> bool:
        return self.action is Action.ALLOW

    def __str__(self) -> str:
        why = f" ({self.reason})" if self.reason else ""
        return f"{self.action.value} by {self.by}{why}"


def allow(turn: Turn, by: str = "end of chain") -> Decision:
    return Decision(Action.ALLOW, turn, by)


def block(turn: Turn, by: str, reason: str) -> Decision:
    return Decision(Action.BLOCK, turn, by, reason)


def escalate(turn: Turn, by: str, reason: str) -> Decision:
    return Decision(Action.ESCALATE, turn, by, reason)
