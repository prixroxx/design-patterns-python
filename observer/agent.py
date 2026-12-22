"""The subject: an agent that runs a model in a loop, calls tools, and says what it's doing.

It publishes events to a bus and that's the end of its responsibility. It doesn't know if
anyone is listening, how many, or what they do with the news. The one thing it does listen
to is a CancelToken, which is how an observer (a budget guard, a user pressing Stop) can
ask it to stop without reaching into it.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from .bus import EventBus
from .events import (
    Event,
    ModelUsage,
    RunCancelled,
    RunFailed,
    RunFinished,
    RunStarted,
    StepStarted,
    TokenStreamed,
    ToolCalled,
    ToolReturned,
)


@dataclass(frozen=True)
class ModelReply:
    """What a model call ends with: some text, maybe a tool call, and the bill."""

    text: str = ""
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0


def count_tokens(text: str) -> int:
    """A stand-in tokenizer: one token per word. Real ones give roughly 1.3 per English word."""
    return len(text.split())


class ScriptedModel:
    """A fake LLM that plays back a script, a few words at a time, like a streaming API.

    `stream(messages)` yields text pieces and then one ModelReply. Deterministic, offline and
    free, which is what you want in tests and demos.
    """

    def __init__(self, script: Iterable[ModelReply], name: str = "scripted-mini", words_per_piece: int = 2) -> None:
        self._script = iter(script)
        self.name, self.words_per_piece = name, words_per_piece

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str | ModelReply]:
        planned = next(self._script)
        words = planned.text.split(" ") if planned.text else []
        for i in range(0, len(words), self.words_per_piece):
            piece = " ".join(words[i : i + self.words_per_piece])
            yield piece if i == 0 else " " + piece
        prompt = " ".join(m["content"] for m in messages)
        yield ModelReply(
            text=planned.text,
            tool=planned.tool,
            args=planned.args,
            input_tokens=planned.input_tokens or count_tokens(prompt),
            output_tokens=planned.output_tokens or count_tokens(planned.text) + (4 if planned.tool else 0),
        )


class CancelToken:
    """A flag an observer can raise to ask the run to stop. Thread-safe, set once."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason = ""

    def cancel(self, reason: str = "cancelled") -> None:
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


_run_ids = itertools.count(1)


class Agent:
    def __init__(self, model: ScriptedModel, tools: dict[str, Callable[..., Any]], bus: EventBus | None = None, *, max_steps: int = 8) -> None:
        self.model, self.tools, self.max_steps = model, tools, max_steps
        self.bus = bus or EventBus()  # no bus given: events go nowhere, and the agent doesn't mind

    def run(self, task: str, *, cancel: CancelToken | None = None, run_id: str | None = None) -> str | None:
        rid = run_id or f"run-{next(_run_ids)}"
        cancel = cancel or CancelToken()
        emit: Callable[[Event], None] = self.bus.publish
        messages = [{"role": "user", "content": task}]
        emit(RunStarted(rid, task=task, model=self.model.name))
        step = 0
        try:
            while step < self.max_steps:
                if cancel.cancelled:
                    break
                step += 1
                emit(StepStarted(rid, step=step))
                reply = None
                for piece in self.model.stream(messages):
                    if isinstance(piece, ModelReply):
                        reply = piece
                    elif not cancel.cancelled:  # stop drawing tokens the moment someone says stop
                        emit(TokenStreamed(rid, step=step, text=piece))
                assert reply is not None, "a model stream must end with a ModelReply"
                emit(ModelUsage(rid, step=step, model=self.model.name, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens))
                if cancel.cancelled:
                    break
                if reply.tool is None:
                    emit(RunFinished(rid, answer=reply.text, steps=step))
                    return reply.text
                emit(ToolCalled(rid, step=step, tool=reply.tool, args=dict(reply.args)))
                try:
                    result, ok = str(self.tools[reply.tool](**reply.args)), True
                except Exception as exc:  # a failing tool is news for the model, not a crash
                    result, ok = f"error: {exc!r}", False
                emit(ToolReturned(rid, step=step, tool=reply.tool, result=result, ok=ok))
                messages.append({"role": "assistant", "content": reply.text or f"[calls {reply.tool}]"})
                messages.append({"role": "tool", "content": result})
            reason = cancel.reason if cancel.cancelled else f"hit max_steps={self.max_steps}"
            emit(RunCancelled(rid, reason=reason, steps=step))
            return None
        except Exception as exc:
            emit(RunFailed(rid, error=repr(exc), steps=step))
            raise
