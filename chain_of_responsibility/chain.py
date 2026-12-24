"""Putting guards in a line, and taking a look at the line.

    link(*guards)    set each guard's `next` to the one after it; return the first
    names(first)     the guards in order, for logs and tests
    build(config)    a chain from config: [("length", {"max_chars": 500}), ("pii", {}), ...]
    run_list(...)    the other way to do it: a plain list of guards and a for loop
"""
from __future__ import annotations

from dataclasses import replace

from .guards import Audit, Guard, InjectionCheck, LengthLimit, PIIScrub, TopicPolicy
from .turns import Decision, Turn, allow

REGISTRY: dict[str, type[Guard]] = {
    "audit": Audit,
    "length": LengthLimit,
    "pii": PIIScrub,
    "injection": InjectionCheck,
    "policy": TopicPolicy,
}


def link(*guards: Guard) -> Guard:
    """Link guards in the order given and return the first.

    Refuses a guard that's already linked to something, or that appears twice: either would make a
    loop, and a loop in a chain is a RecursionError with a very long traceback.
    """
    if not guards:
        raise ValueError("a chain needs at least one guard")
    seen: set[int] = set()
    for g in guards:
        if id(g) in seen:
            raise ValueError(f"{g!r} appears twice in the chain")
        if g.next is not None:
            raise ValueError(f"{g!r} is already linked to {g.next!r}")
        seen.add(id(g))
    for a, b in zip(guards, guards[1:]):
        a.next = b
    return guards[0]


def names(first: Guard | None) -> list[str]:
    out, seen = [], set()
    while first is not None:
        if id(first) in seen:
            raise ValueError("the chain loops back on itself")
        seen.add(id(first))
        out.append(first.name)
        first = first.next
    return out


def guards_of(first: Guard | None) -> list[Guard]:
    out = []
    while first is not None:
        out.append(first)
        first = first.next
    return out


def find(first: Guard | None, kind: type[Guard]) -> Guard | None:
    return next((g for g in guards_of(first) if isinstance(g, kind)), None)


def build(config: list[tuple[str, dict]]) -> Guard:
    """A chain from config, in the order listed. The order is the policy, so it lives in one place."""
    unknown = [n for n, _ in config if n not in REGISTRY]
    if unknown:
        raise ValueError(f"unknown guards: {unknown}; known: {sorted(REGISTRY)}")
    return link(*(REGISTRY[n](**opts) for n, opts in config))


DEFAULT = [("audit", {}), ("length", {}), ("pii", {}), ("injection", {}), ("policy", {})]


def run_list(guards: list[Guard], turn: Turn) -> Decision:
    """The loop version. Same guards, same `step`, no `next` links.

    It's easier to read and to reorder, and a long list can't blow the recursion limit. What it
    can't do is run anything after the rest of the line has decided, so a guard like Audit, which
    works on the way back, has nowhere to go: you put that around the loop instead.
    """
    trail = []
    for g in guards:
        trail.append(g.name)
        result = g.step(turn)
        if isinstance(result, Decision):
            return replace(result, trail=tuple(trail))
        turn = result
    return replace(allow(turn), trail=tuple(trail))
