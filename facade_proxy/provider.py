"""The far side: a model behind an API key, which is slow to set up and strict about rate.

Nothing here is a pattern. It's the expensive, touchy thing the proxy in proxy.py stands in for,
faked so the tests run in microseconds and say exactly what happened. Time is a FakeClock, so
"two seconds to start" costs no real seconds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


class FakeClock:
    """Time you can read and spend without waiting. `sleep` just moves the hands."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.t += seconds


class Overloaded(Exception):
    """What the provider says when you send too much too fast: HTTP 429, in effect."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"429: too many requests, retry after {retry_after:.2f}s")
        self.retry_after = retry_after


@dataclass
class Provider:
    """The provider's side of the line. It allows `max_per_second` requests in any rolling second,
    across every client that holds a key, and refuses the rest. Opening a session (fetching
    credentials, a connection pool, a warm-up call) costs `setup_seconds` of the clock."""

    clock: FakeClock
    max_per_second: int = 5
    setup_seconds: float = 2.0
    call_seconds: float = 0.05
    sessions: int = 0  # how many times a client paid the setup cost
    served: list[float] = field(default_factory=list)  # when each accepted request arrived
    refused: int = 0
    prompts: list[str] = field(default_factory=list)

    def open_session(self) -> None:
        self.clock.sleep(self.setup_seconds)
        self.sessions += 1

    def serve(self, prompt: str) -> str:
        now = self.clock.now()
        recent = [t for t in self.served if t > now - 1.0]
        if len(recent) >= self.max_per_second:
            self.refused += 1
            raise Overloaded(retry_after=recent[0] + 1.0 - now)
        self.served.append(now)
        self.prompts.append(prompt)
        self.clock.sleep(self.call_seconds)
        return scripted_answer(prompt)

    def busiest_second(self) -> int:
        """The most requests accepted in any rolling second: what the provider's limit is checked against."""
        return max((sum(1 for u in self.served if t - 1.0 < u <= t) for t in self.served), default=0)


SOURCE = re.compile(r"^\[(\d+)\] (.+)$", re.M)


def scripted_answer(prompt: str) -> str:
    """A stand-in model that answers from the first source in the prompt and cites it, and says it
    doesn't know when there are none. Deterministic, so tests can check the plumbing, not the prose."""
    found = SOURCE.findall(prompt)
    if not found:
        return "I don't know."
    n, text = found[0]
    first = text.split(". ")[0].rstrip(".")
    return f"{first} [{n}]."


class HostedModel:
    """The real subject. Constructing one opens a session, which is the slow part."""

    def __init__(self, provider: Provider, name: str = "support-model-v2") -> None:
        self.provider = provider
        self.name = name
        provider.open_session()

    def complete(self, prompt: str) -> str:
        return self.provider.serve(prompt)
