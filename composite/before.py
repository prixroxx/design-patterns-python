"""Where we start: an orchestrator that knows about every kind of team member, and asks which one it has.

Three kinds of member, each a plain dataclass with different fields:

    ToolDef    a function
    AgentDef   a model with a planner and a list of members
    PanelDef   added later, for fact checking: asks several tools the same thing

Every operation is an isinstance ladder over those three kinds: one to describe members to the model,
one to run them, one to list every tool for the security review. Three ladders, three chances to get a
new kind a little wrong, and the tests in tests/test_composite.py found one bug in each:

    1. run_member() handles a PanelDef's answers but forgets its cost, so the bill is higher than the report.
    2. inventory() has no PanelDef branch at all, so the fact checker's tools never reach the security review.
    3. run_member() starts a nested agent at depth 0 again, so MAX_DEPTH never trips, and a team that
       ends up containing itself recurses until Python gives up.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Callable

from .agents import Call, Final, prompt_tokens
from .parts import Spec

MAX_DEPTH = 6
MAX_STEPS = 8


@dataclass
class ToolDef:
    name: str
    fn: Callable[..., object]
    price: float = 0.0


@dataclass
class AgentDef:
    name: str
    goal: str
    planner: object
    members: list = field(default_factory=list)
    usd_per_1k: float = 0.002


@dataclass
class PanelDef:
    name: str
    description: str
    members: list
    join: Callable[[dict], str]


def describe(member) -> Spec:
    """Ladder 1: what the model is told about a member."""
    if isinstance(member, ToolDef):
        doc = (inspect.getdoc(member.fn) or "").split("\n")[0]
        return Spec(member.name, doc, tuple(inspect.signature(member.fn).parameters))
    if isinstance(member, AgentDef):
        return Spec(member.name, member.goal, ("task",))
    if isinstance(member, PanelDef):
        return Spec(member.name, member.description, ("claim",))
    raise TypeError(f"don't know how to describe {member!r}")


def run_member(member, args: dict, depth: int) -> tuple[str, float]:
    """Ladder 2: run one member. Returns (answer, cost in dollars)."""
    if isinstance(member, ToolDef):
        return str(member.fn(**args)), member.price
    if isinstance(member, AgentDef):
        if depth > MAX_DEPTH:
            raise RuntimeError("too deep")
        return run_agent(member, args["task"])  # BUG 3: depth isn't passed on, so it restarts at 0
    if isinstance(member, PanelDef):
        answers = {m.name: str(m.fn(**args)) for m in member.members}
        return member.join(answers), 0.0  # BUG 1: the panel's tools cost money, and none of it is counted
    raise TypeError(f"don't know how to run {member!r}")


def run_agent(agent: AgentDef, task: str, depth: int = 0) -> tuple[str, float]:
    specs = [describe(m) for m in agent.members]
    by_name = {m.name: m for m in agent.members}
    history: list[tuple[Call, str]] = []
    cost = 0.0
    for _ in range(MAX_STEPS):
        cost += prompt_tokens(task, specs, history) * agent.usd_per_1k / 1000
        move = agent.planner.decide(task, specs, history)
        if isinstance(move, Final):
            return move.text, round(cost, 6)
        out, spent = run_member(by_name[move.name], move.args, depth + 1)
        cost += spent
        history.append((move, out))
    raise RuntimeError("no final answer")


def inventory(agent: AgentDef, prefix: str = "") -> list[str]:
    """Ladder 3: every tool in the team, for the security review."""
    out = []
    for m in agent.members:
        if isinstance(m, ToolDef):
            out.append(f"{prefix}{agent.name}/{m.name}")
        elif isinstance(m, AgentDef):
            out.extend(inventory(m, f"{prefix}{agent.name}/"))
        # BUG 2: no PanelDef branch. It was added to the other two ladders in March, not this one.
    return out
