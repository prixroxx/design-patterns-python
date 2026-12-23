"""The component: what a chat model client looks like, and a fake one to wrap.

Everything in decorators.py wraps an `LLMClient`. A real one would call a provider's API; the
FakeLLM here is deterministic, offline, free, and can be told to fail, which is what you want
for tests, demos and diagrams.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Protocol, runtime_checkable


# ---------------------------------------------------------------- the messages

@dataclass(frozen=True)
class Request:
    """Everything that can change the answer. Frozen, so a decorator can't edit it in place."""

    prompt: str
    model: str = "fake-mini"
    system: str = ""
    temperature: float = 0.0
    max_tokens: int = 256


@dataclass(frozen=True)
class Response:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cached: bool = False


# ---------------------------------------------------------------- what can go wrong

class LLMError(Exception):
    """Anything a client can raise."""


class TransientError(LLMError):
    """Overloaded, timed out, connection dropped: the same request may well work in a moment."""

    def __init__(self, message: str = "temporarily unavailable", retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class RateLimited(TransientError):
    """HTTP 429. Providers usually say how long to wait in a Retry-After header."""


class BadRequest(LLMError):
    """HTTP 400: the request itself is wrong. Sending it again gets the same answer, slower."""


@dataclass(frozen=True)
class MidStream:
    """A scripted failure for `FakeLLM.stream`: raise `error` after `after` pieces have gone out."""

    error: Exception
    after: int = 1


# ---------------------------------------------------------------- the interface

@runtime_checkable
class LLMClient(Protocol):
    """The component interface. The real client and every decorator promise this one method."""

    def complete(self, request: Request) -> Response: ...


def count_tokens(text: str) -> int:
    """A stand-in tokenizer: one token per word. Real ones give roughly 1.3 per English word."""
    return len(text.split())


class FakeTime:
    """A clock you move by hand. `sleep` moves it instead of waiting, so retries take no time."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


# ---------------------------------------------------------------- the concrete component

class FakeLLM:
    """A stand-in for a provider's client.

    - `answers` maps prompts to replies; anything else gets a polite echo.
    - A temperature above 0 adds a note to the reply, so you can see when it mattered.
    - `failures` is a script: each call takes the next item and raises it if it's an exception
      (None means "this call works"). For `stream`, a MidStream item fails part-way through.
    - `calls` records every request that reached the "network", which is what tests count.
    - With a FakeTime and a latency, each call moves the clock, so traces have real-looking times.
    """

    def __init__(
        self,
        answers: dict[str, str] | None = None,
        failures: Iterable[Exception | MidStream | None] = (),
        clock: FakeTime | None = None,
        latency: float = 0.0,
    ) -> None:
        self.answers = dict(answers or {})
        self._failures = list(failures)
        self.clock, self.latency = clock, latency
        self.calls: list[Request] = []

    # the one method the interface asks for
    def complete(self, request: Request) -> Response:
        self.calls.append(request)
        self._wait()
        failure = self._failures.pop(0) if self._failures else None
        if isinstance(failure, MidStream):
            failure = failure.error
        if failure is not None:
            raise failure
        return self._reply(request)

    # extras that real clients have too, and that decorators have to decide what to do about
    def stream(self, request: Request) -> Iterator[str]:
        """Yield the reply a word at a time."""
        self.calls.append(request)
        self._wait()
        failure = self._failures.pop(0) if self._failures else None
        if isinstance(failure, Exception):
            raise failure
        words = self._reply(request).text.split(" ")
        for i, word in enumerate(words):
            if isinstance(failure, MidStream) and i == failure.after:
                raise failure.error
            yield word if i == 0 else " " + word

    def count_tokens(self, text: str) -> int:
        return count_tokens(text)

    # internals
    def _wait(self) -> None:
        if self.clock is not None:
            self.clock.sleep(self.latency)
            self.clock.sleeps.pop()  # model latency isn't a sleep anyone asked for

    def _reply(self, request: Request) -> Response:
        if not request.prompt.strip():
            raise BadRequest("prompt is empty")
        text = self.answers.get(request.prompt, f"You asked: {request.prompt}")
        if request.temperature > 0:
            text += f" (riffing at temperature {request.temperature:g})"
        words = text.split(" ")[: request.max_tokens]
        text = " ".join(words)
        return Response(
            text=text,
            model=request.model,
            input_tokens=count_tokens(f"{request.system} {request.prompt}"),
            output_tokens=len(words),
        )
