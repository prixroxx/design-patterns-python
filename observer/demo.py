"""End to end: one agent run, four observers, then the same run with a budget it can't afford.

    python -m observer.demo
"""
from __future__ import annotations

import io
import json

from .agent import Agent, CancelToken, ModelReply, ScriptedModel
from .bus import EventBus
from .events import CostUpdated, ModelUsage
from .observers import BudgetGuard, ConsoleStream, CostMeter, JsonlTrace, Recorder

TASK = "My PLA print's corners lift off the plate. What should I change, and is there enough PLA left for a 180 g print?"

GUIDE = {
    "warping": "Warping: plastic shrinks as it cools, and the corners cool first. Raise the bed to 65 C, "
    "add a brim, and keep drafts off the printer.",
    "adhesion": "Adhesion: wash the plate with dish soap and warm water. Fingerprints are the usual culprit.",
}
SPOOLS = {"PLA": 212, "PETG": 640}  # grams left


def search_guide(query: str) -> str:
    hits = [text for key, text in GUIDE.items() if key in query.lower()]
    return hits[0] if hits else "no match"


def spool_left(material: str) -> str:
    return f"{SPOOLS[material]} g of {material} left"


TOOLS = {"search_guide": search_guide, "spool_left": spool_left}

PRICES = {
    "scripted-mini": (0.15, 0.60),   # USD per million tokens (made-up numbers)
    "scripted-large": (15.0, 75.0),  # a hundred times dearer, for the budget demo
}


def script() -> list[ModelReply]:
    return [
        ModelReply(text="Let me check the warping section of your guide.", tool="search_guide", args={"query": "warping"}),
        ModelReply(text="Now the PLA spool.", tool="spool_left", args={"material": "PLA"}),
        ModelReply(
            text="The corners lift because PLA shrinks as it cools and the corners cool first. "
            "Raise the bed to 65 C, add a brim and keep the enclosure door shut. "
            "You have 212 g of PLA, so a 180 g print fits with about 30 g to spare."
        ),
    ]


def wire(bus: EventBus, out: io.TextIOBase, trace: io.TextIOBase, *, limit_usd: float | None = None):
    """All the wiring lives here, outside the agent. Swap any line and the agent doesn't change."""
    cancel = CancelToken()
    meter = CostMeter(PRICES, bus=bus)
    recorder = Recorder()
    bus.subscribe(ConsoleStream(out))
    bus.subscribe(JsonlTrace(trace))
    bus.subscribe(meter, to=ModelUsage)
    bus.subscribe(recorder)
    if limit_usd is not None:
        bus.subscribe(BudgetGuard(limit_usd, cancel), to=CostUpdated)
    return cancel, meter, recorder


def run_once(model_name: str = "scripted-mini", *, limit_usd: float | None = None, run_id: str = "run-1"):
    bus = EventBus()
    out, trace = io.StringIO(), io.StringIO()
    cancel, meter, recorder = wire(bus, out, trace, limit_usd=limit_usd)
    agent = Agent(ScriptedModel(script(), name=model_name), TOOLS, bus)
    answer = agent.run(TASK, cancel=cancel, run_id=run_id)
    return {"answer": answer, "ui": out.getvalue(), "trace": trace.getvalue(), "cost": meter.total(run_id),
            "tokens": meter.tokens[run_id], "events": recorder.events}


def main() -> None:
    first = run_once()
    print(first["ui"], end="")
    lines = first["trace"].splitlines()
    print(f"cost ${first['cost']:.6f} for {first['tokens']} tokens; the trace has {len(lines)} lines, including:")
    for line in lines:
        if '"ModelUsage"' in line or '"CostUpdated"' in line:
            print("   ", line)
        if '"CostUpdated"' in line:
            break
    print()
    second = run_once("scripted-large", limit_usd=0.0025, run_id="run-2")
    print(second["ui"], end="")
    print(f"cost ${second['cost']:.6f}; answer: {second['answer']!r}")
    kinds = [e.kind for e in second["events"]]
    print("events:", " ".join(dict.fromkeys(kinds)))


if __name__ == "__main__":
    main()
