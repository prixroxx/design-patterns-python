"""Prototype: make new objects by copying a configured one, not by building each from scratch.

A support agent takes a dozen settings, a tool list and a system prompt to set up. Once one is set
up right, new ones (one per customer conversation) are copies of it. The work is in deciding what
each copy gets of its own and what they all share.
"""
from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field, replace


class Client:
    """The model client: one per process, with a connection pool and a lock. Not something to copy."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._lock = threading.Lock()
        self.calls = 0

    def complete(self, prompt: str) -> str:
        with self._lock:
            self.calls += 1
        return f"[{self.name}] ok"


@dataclass
class Agent:
    name: str
    system: str
    tools: list[str]
    settings: dict
    memory: list[str] = field(default_factory=list)
    client: Client | None = None

    def remember(self, line: str) -> None:
        self.memory.append(line)

    def clone(self, **changes) -> "Agent":
        """Copy everything that belongs to one conversation, and share the client.
        The memo tells deepcopy 'this one is already copied: it's itself'."""
        new = copy.deepcopy(self, memo={id(self.client): self.client})
        for key, value in changes.items():
            setattr(new, key, value)
        return new


class Prototypes:
    """A registry of configured agents to copy from (the book's 'prototype manager')."""

    def __init__(self) -> None:
        self._protos: dict[str, Agent] = {}

    def register(self, key: str, agent: Agent) -> None:
        self._protos[key] = agent

    def spawn(self, key: str, **changes) -> Agent:
        return self._protos[key].clone(**changes)

    def __contains__(self, key: str) -> bool:
        return key in self._protos


def support_agent(client: Client) -> Agent:
    return Agent(
        name="support",
        system="You help customers of a small toy workshop. Cite the policy you use.",
        tools=["lookup_order", "refund", "send_email"],
        settings={"temperature": 0.2, "max_steps": 8, "approval": {"refund": "human"}},
        client=client,
    )


# ------------------------------------------------------------------ the Python way: immutable specs and replace()

@dataclass(frozen=True)
class EvalCase:
    """A frozen case: tuples, not lists, so a shallow copy is a safe copy."""

    question: str
    expected: str
    tags: tuple[str, ...] = ()
    temperature: float = 0.0
    system: str = "Answer from the policy only."


def variants(base: EvalCase, temperatures=(0.0, 0.7), systems=("Answer from the policy only.", "Be brief.")) -> list[EvalCase]:
    """Every combination, each a copy of the base with two fields changed."""
    return [replace(base, temperature=t, system=s) for t in temperatures for s in systems]


# ------------------------------------------------------------------ before: copy.copy and hope

def before_spawn(template: Agent, name: str) -> Agent:
    new = copy.copy(template)  # a new Agent... whose lists and dicts are the template's own
    new.name = name
    return new
