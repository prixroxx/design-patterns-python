"""The same lifecycle as data: a transition table.

states.py says what each state *does*. This file says only which moves exist. It's small enough to
read in one go, it can be checked (can every state be reached? can every live state still end?), and
it can be drawn. The tests run every story through the classes and check that each move they make is
in this table, and that every row of the table is made by at least one of them. So the picture in the
README can't quietly drift away from the code.

    TABLE           (state, event, why) -> next state
    QUIET           (state, event) pairs that are accepted and change nothing
    kind()          "moves", "quiet" or "illegal" for any state and event
    check()         a list of problems: unreachable states, live states with no way to end
    mermaid()       the table as a Mermaid state diagram, for docs that render it
    TableRun        a tiny machine that runs on the table alone: legal moves, no behaviour
"""
from __future__ import annotations

START = "planning"
FINAL = frozenset({"done"})
STATE_NAMES = ("planning", "acting", "waiting", "done")
EVENTS = ("step", "approve", "reject", "cancel", "expire")

TABLE: dict[tuple[str, str, str], str] = {
    ("planning", "step", "think"): "planning",
    ("planning", "step", "tool"): "acting",
    ("planning", "step", "risky tool"): "waiting",
    ("planning", "step", "finish"): "done",
    ("planning", "step", "step limit"): "done",
    ("planning", "cancel", "cancelled"): "done",
    ("acting", "step", "tool ok"): "planning",
    ("acting", "step", "tool error"): "planning",
    ("acting", "step", "transient, retry"): "acting",
    ("acting", "step", "gave up"): "planning",
    ("acting", "step", "step limit"): "done",
    ("acting", "cancel", "cancelled"): "done",
    ("waiting", "approve", "approved"): "acting",
    ("waiting", "reject", "rejected"): "planning",
    ("waiting", "expire", "expired"): "done",
    ("waiting", "cancel", "cancelled"): "done",
}
QUIET = frozenset({("waiting", "step")})


def kind(state: str, event: str) -> str:
    if (state, event) in QUIET:
        return "quiet"
    if any(s == state and e == event for s, e, _ in TABLE):
        return "moves"
    return "illegal"


def targets(state: str) -> set[str]:
    return {t for (s, _, _), t in TABLE.items() if s == state}


def reachable(start: str = START) -> set[str]:
    seen, todo = {start}, [start]
    while todo:
        for t in targets(todo.pop()):
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return seen


def check() -> list[str]:
    problems = [f"{s} can't be reached from {START}" for s in STATE_NAMES if s not in reachable()]
    for s in STATE_NAMES:
        if s in FINAL:
            if targets(s):
                problems.append(f"{s} is final but has moves out")
        elif not (reachable(s) & FINAL):
            problems.append(f"{s} can never end")
    for (s, e, _), t in TABLE.items():
        if s not in STATE_NAMES or t not in STATE_NAMES or e not in EVENTS:
            problems.append(f"unknown name in row {s}, {e} -> {t}")
    return problems


def mermaid() -> str:
    lines = ["stateDiagram-v2", f"    [*] --> {START}"]
    for (s, e, why), t in TABLE.items():
        label = why if e == "step" else f"{e}"
        lines.append(f"    {s} --> {t}: {label}")
    lines += [f"    {s} --> [*]" for s in sorted(FINAL)]
    return "\n".join(lines)


class TableRun:
    """Moves on the table and nothing else: no planner, no tools. Good for a UI that only needs to know
    which buttons to show, or for checking a sequence of events someone sent you."""

    def __init__(self) -> None:
        self.state = START
        self.log: list[tuple[str, str, str]] = []

    def fire(self, event: str, why: str | None = None) -> str:
        if (self.state, event) in QUIET:
            return self.state
        rows = [(w, t) for (s, e, w), t in TABLE.items() if s == self.state and e == event and (why is None or w == why)]
        if len(rows) != 1:
            raise ValueError(f"{event} ({why or 'any'}) is not one move from {self.state}: {len(rows)} rows match")
        why_, target = rows[0]
        self.log.append((self.state, f"{event}: {why_}", target))
        self.state = target
        return target

    def allowed(self) -> list[str]:
        return [e for e in EVENTS if kind(self.state, e) != "illegal"]
