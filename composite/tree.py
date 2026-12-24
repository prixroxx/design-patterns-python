"""Operations over a whole tree, written once, with no isinstance anywhere.

Each one uses only what every Component has: `name`, `kind`, `spec()` and `children()`. So a new kind
of node (a router, a critic, a human-approval step) is included the day it's written.
"""
from __future__ import annotations

from typing import Iterator

from .parts import Component, CycleError, Event, Usage


def paths(root: Component, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Component]]:
    """Every node with its full path. Paths, not names, because two teams may both have a `search`."""
    here = prefix + (root.name,)
    yield here, root
    for child in root.children():
        yield from paths(child, here)


def render(root: Component) -> str:
    """The tree as text, the way `tree` draws a folder."""
    lines = [f"{root.name}  [{root.kind}]"]

    def draw(node: Component, indent: str) -> None:
        kids = node.children()
        for i, child in enumerate(kids):
            last = i == len(kids) - 1
            lines.append(f"{indent}{'└── ' if last else '├── '}{child.name}  [{child.kind}]")
            draw(child, indent + ("    " if last else "│   "))

    draw(root, "")
    return "\n".join(lines)


def inventory(root: Component) -> list[str]:
    """Every tool anywhere in the tree, by path: the list a security review signs off."""
    return ["/".join(p) for p, node in paths(root) if not node.children() and node.kind == "tool"]


def find(root: Component, path: str) -> Component:
    """`find(team, "researcher/fact_checker")`: a node by its path below the root."""
    node = root
    for name in filter(None, path.split("/")):
        node = next((c for c in node.children() if c.name == name), None)
        if node is None:
            raise KeyError(path)
    return node


def depth(root: Component) -> int:
    return max(d for d, _ in root.walk())


def validate(root: Component) -> list[str]:
    """Problems with a tree's shape, before anything runs. An empty list means it's fine.

    `add()` already refuses loops and duplicate names, so this is for trees assembled some other way
    (deserialised, built by hand, changed after the fact)."""
    problems: list[str] = []

    def visit(node: Component, trail: tuple[Component, ...]) -> None:
        if any(node is t for t in trail):
            problems.append("loop: " + " -> ".join(t.name for t in trail + (node,)))
            return
        names = [c.name for c in node.children()]
        for name in sorted({n for n in names if names.count(n) > 1}):
            problems.append(f"{node.name} has two children called {name!r}")
        if node.children() == () and node.kind != "tool":
            problems.append(f"{node.name} is an empty {node.kind}")
        for child in node.children():
            visit(child, trail + (node,))

    visit(root, ())
    return problems


def check(root: Component) -> None:
    problems = validate(root)
    if problems:
        raise CycleError("; ".join(problems), (root.name,))


def rollup(events: list[Event]) -> dict[str, Usage]:
    """From a run's trace: each path's subtree usage, summed over every time that node was called."""
    out: dict[str, Usage] = {}
    for ev in events:
        if ev.what == "exit":
            key = "/".join(ev.path)
            out[key] = out.get(key, Usage()) + ev.detail.usage
    return out
