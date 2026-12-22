"""The observers. Each one does one job and knows nothing about the others or about the agent."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import IO, Mapping

from .agent import CancelToken
from .bus import EventBus
from .events import (
    CostUpdated,
    Event,
    ModelUsage,
    RunCancelled,
    RunFailed,
    RunFinished,
    RunStarted,
    TokenStreamed,
    ToolCalled,
    ToolReturned,
)


class ConsoleStream:
    """The "UI": prints tokens as they arrive and tool calls on their own lines."""

    def __init__(self, out: IO[str] | None = None) -> None:
        self.out = out or sys.stdout
        self._mid_line = False

    def __call__(self, event: Event) -> None:
        match event:
            case RunStarted(task=task):
                self._line(f"> {task}")
            case TokenStreamed(text=text):
                self.out.write(text)
                self._mid_line = True
            case ToolCalled(tool=tool, args=args):
                self._line(f"  -> {tool}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
            case ToolReturned(tool=tool, result=result, ok=ok):
                self._line(f"  <- {tool}: {result if ok else '[failed] ' + result}")
            case RunFinished(steps=steps):
                self._line(f"[done in {steps} steps]")
            case RunCancelled(reason=reason):
                self._line(f"[stopped: {reason}]")
            case RunFailed(error=error):
                self._line(f"[failed: {error}]")
        self.out.flush()

    def _line(self, text: str) -> None:
        if self._mid_line:
            self.out.write("\n")
        self.out.write(text + "\n")
        self._mid_line = False


class JsonlTrace:
    """Writes every event it's given as one JSON line. Point it at a file, or at StringIO in tests."""

    def __init__(self, fp: IO[str], *, skip: tuple[type[Event], ...] = (TokenStreamed,)) -> None:
        self.fp, self.skip, self.lines = fp, skip, 0

    def __call__(self, event: Event) -> None:
        if isinstance(event, self.skip):
            return
        self.fp.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
        self.lines += 1


class CostMeter:
    """Adds up what each run costs, from ModelUsage events and a price table.

    If you give it a bus, it publishes CostUpdated after every call, so other observers
    (BudgetGuard) can react to the running total without depending on the meter directly
    or on being notified after it.
    """

    def __init__(self, prices: Mapping[str, tuple[float, float]], bus: EventBus | None = None) -> None:
        self.prices = dict(prices)  # model -> (USD per million input tokens, per million output tokens)
        self.bus = bus
        self.by_run: dict[str, float] = defaultdict(float)
        self.tokens: dict[str, int] = defaultdict(int)

    def __call__(self, event: ModelUsage) -> None:
        p_in, p_out = self.prices.get(event.model, (0.0, 0.0))
        self.by_run[event.run_id] += (event.input_tokens * p_in + event.output_tokens * p_out) / 1_000_000
        self.tokens[event.run_id] += event.input_tokens + event.output_tokens
        if self.bus is not None:
            self.bus.publish(CostUpdated(event.run_id, total_usd=self.by_run[event.run_id]))

    def total(self, run_id: str) -> float:
        return self.by_run.get(run_id, 0.0)


class BudgetGuard:
    """Asks the run to stop once its cost passes a limit. It never touches the agent:
    it raises a flag (CancelToken) that the agent checks. Observers that talk back should
    talk through something the subject chose to expose, not by reaching in."""

    def __init__(self, limit_usd: float, cancel: CancelToken) -> None:
        self.limit_usd, self.cancel = limit_usd, cancel
        self.tripped_at: float | None = None

    def __call__(self, event: CostUpdated) -> None:
        if event.total_usd > self.limit_usd and self.tripped_at is None:
            self.tripped_at = event.total_usd
            self.cancel.cancel(f"budget ${self.limit_usd:.4f} exceeded (${event.total_usd:.4f})")


class Recorder:
    """Keeps every event it sees. The test suite's best friend."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def __call__(self, event: Event) -> None:
        self.events.append(event)

    @property
    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]
