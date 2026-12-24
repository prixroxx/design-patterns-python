"""An end-to-end run: a lesson-planning team of agents and tools, run as one thing.

    python -m composite.demo

Then the same team from before.py, the bill it reports and the tools it lists, and then the same team
with a budget that runs out four levels down.
"""
from __future__ import annotations

from . import before, tree
from .lesson import TASK, make_before_team, make_team
from .parts import Budget, TreeError, run_tree


def run() -> str:
    team = make_team()
    lines = [tree.render(team), ""]
    result, ledger = run_tree(team, {"task": TASK})
    lines.append(f"task:   {TASK}")
    lines.append(f"answer: {result.output}")
    lines.append(f"usage:  {result.usage}")
    lines.append(f"ledger: {ledger.spent}")
    lines.append("")
    lines.append("what lesson_planner's model was shown (two of these are whole teams):")
    for spec in team.planner.seen[0]:
        lines.append(f"  {spec.line()}")
    lines.append("")
    lines.append("cost by subtree:")
    for path, usage in tree.rollup(ledger.events).items():
        lines.append(f"  {path:<52} ${usage.usd:.4f}  {usage.model_calls} model, {usage.tool_calls} tool")
    lines.append("")
    lines.append(f"tools for the security review ({len(tree.inventory(team))}):")
    lines += [f"  {p}" for p in tree.inventory(team)]
    return "\n".join(lines)


def compare() -> str:
    old = make_before_team()
    _, reported = before.run_agent(old, TASK)
    result, ledger = run_tree(make_team(), {"task": TASK})
    lines = ["== before.py, the same team",
             f"reported cost: ${reported:.4f}   actual bill: ${ledger.spent.usd:.4f}",
             f"tools listed for review: {len(before.inventory(old))} of {len(tree.inventory(make_team()))}"]
    missing = sorted(set(tree.inventory(make_team())) - set(before.inventory(old)))
    lines.append(f"missing: {missing}")
    return "\n".join(lines)


def stops() -> str:
    lines = []
    for label, budget in (("a $0.01 budget", Budget(max_usd=0.01)), ("at most 2 levels deep", Budget(max_depth=2))):
        lines.append(f"== {label}")
        try:
            run_tree(make_team(), {"task": TASK}, budget)
        except TreeError as err:
            lines.append(f"{type(err).__name__} at {err.where()}: {err}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run())
    print()
    print(compare())
    print()
    print(stops())
