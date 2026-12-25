"""Memento: save an object's state so you can put it back later, without exposing its insides.

An agent's conversation is the originator. Before a risky step it saves a snapshot (the memento),
a frozen thing nobody else edits. A caretaker keeps the snapshots by label. If the step goes
nowhere, the conversation is rolled back to the snapshot and tries something else, as if the dead
end never happened, and the tokens it cost don't count against what comes next.
"""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    role: str
    text: str


@dataclass(frozen=True)
class Snapshot:
    """The memento. Frozen and made of tuples, so it can't change after it's taken, and cheap to
    take: the turns it shares with the live conversation are the same objects, not copies."""

    label: str
    turns: tuple[Turn, ...]
    facts: tuple[tuple[str, str], ...]
    tokens: int

    def to_json(self) -> str:
        return json.dumps({"label": self.label, "turns": [[t.role, t.text] for t in self.turns],
                           "facts": [list(kv) for kv in self.facts], "tokens": self.tokens})

    @classmethod
    def from_json(cls, data: str) -> "Snapshot":
        d = json.loads(data)
        return cls(d["label"], tuple(Turn(*t) for t in d["turns"]), tuple(tuple(kv) for kv in d["facts"]), d["tokens"])


class Conversation:
    """The originator: the only thing that knows how to make a snapshot of itself or take one back."""

    def __init__(self, system: str) -> None:
        self._turns: list[Turn] = [Turn("system", system)]
        self._facts: dict[str, str] = {}
        self.tokens = len(system.split())

    def add(self, role: str, text: str) -> None:
        self._turns.append(Turn(role, text))
        self.tokens += len(text.split())

    def learn(self, key: str, value: str) -> None:
        self._facts[key] = value

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(self._turns)

    @property
    def facts(self) -> dict[str, str]:
        return dict(self._facts)

    def save(self, label: str) -> Snapshot:
        return Snapshot(label, tuple(self._turns), tuple(sorted(self._facts.items())), self.tokens)

    def restore(self, snap: Snapshot) -> None:
        self._turns = list(snap.turns)
        self._facts = dict(snap.facts)
        self.tokens = snap.tokens


class Checkpoints:
    """The caretaker: keeps snapshots in order, by label, and never looks inside one."""

    def __init__(self, keep: int = 20) -> None:
        self.keep = keep
        self._stack: list[Snapshot] = []

    def save(self, conv: Conversation, label: str) -> Snapshot:
        snap = conv.save(label)
        self._stack.append(snap)
        del self._stack[:-self.keep]
        return snap

    def rollback(self, conv: Conversation, label: str) -> Snapshot:
        """Back to the newest snapshot with this label; later ones are dropped, like an undo stack."""
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i].label == label:
                snap = self._stack[i]
                del self._stack[i + 1:]
                conv.restore(snap)
                return snap
        raise KeyError(f"no checkpoint called {label!r}")

    @property
    def labels(self) -> list[str]:
        return [s.label for s in self._stack]


# ------------------------------------------------------------------ a story: try one way, roll back, try another

def lookup_by_email(email: str) -> str:
    return "error: 3 customers share this email; please give an order number"


def lookup_by_order(number: str) -> str:
    return f"order {number}: shadow puzzle, delivered 2 Dec, paid by card"


def story(log: list | None = None) -> tuple[Conversation, Checkpoints, list]:
    """The demo's run. `log` collects what happened, step by step, for the animation."""
    log = [] if log is None else log
    conv = Conversation("You are the workshop's support agent.")
    cps = Checkpoints()

    def note(event, detail=""):
        log.append((event, detail, len(conv.turns), conv.tokens, list(cps.labels)))

    conv.add("user", "My puzzle arrived cracked. Order 1042, asha@example.com. Can I get a refund?")
    note("turn", "user asks")
    cps.save(conv, "before lookup")
    note("save", "before lookup")
    conv.add("assistant", "plan A: look the customer up by email")
    conv.add("tool", lookup_by_email("asha@example.com"))
    conv.learn("customer", "unknown")
    note("turn", "plan A fails")
    conv.add("assistant", "the lookup was ambiguous; I'll ask the customer which account")
    note("turn", "plan A goes nowhere")
    cps.rollback(conv, "before lookup")
    note("rollback", "before lookup")
    conv.add("assistant", "plan B: look the order up by number")
    conv.add("tool", lookup_by_order("1042"))
    conv.learn("order", "1042")
    note("turn", "plan B works")
    cps.save(conv, "order found")
    note("save", "order found")
    conv.add("assistant", "Sorry it arrived cracked. A refund for order 1042 is on its way to your card.")
    note("turn", "answer")
    return conv, cps, log


# ------------------------------------------------------------------ before: "saving" by keeping a reference

class BeforeAgent:
    def __init__(self):
        self.turns = [("system", "You are the workshop's support agent.")]

    def checkpoint(self):
        return self.turns  # the same list, not a copy of it

    def rollback(self, saved):
        self.turns = saved
