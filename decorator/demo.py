"""An end-to-end run: one fake model, three decorators, two orders.

    python -m decorator.demo

Time is fake (FakeTime), so the retries don't wait and the output is the same every run.
"""
from __future__ import annotations

from .decorators import Caching, Tracer
from .llm import FakeLLM, FakeTime, RateLimited, Request
from .stack import build, find, innermost, layers

QUESTION = "What does the Decorator pattern do?"
ANSWERS = {QUESTION: "It wraps an object in another with the same interface, to add behaviour on the way through."}


def make_stack(order: list[str], failures=(RateLimited("429 Too Many Requests", retry_after=1.0),)):
    """A FakeLLM that's slow (400 ms) and rate-limits the first call, wrapped in `order`."""
    clock = FakeTime()
    tracer = Tracer(clock=clock.now)
    llm = FakeLLM(ANSWERS, failures=list(failures), clock=clock, latency=0.4)
    options = {
        "tracing": {"tracer": tracer},
        "caching": {},
        "retrying": {"sleep": clock.sleep, "jitter": lambda: 1.0},
    }
    client = build(llm, [(name, options[name]) for name in order])
    return client, tracer, clock


def session(client) -> list[str]:
    """The same three calls every time: ask, ask again, ask with some temperature."""
    out = []
    for label, request in (
        ("first ask", Request(QUESTION)),
        ("same again", Request(QUESTION)),
        ("warmer", Request(QUESTION, temperature=0.7)),
    ):
        r = client.complete(request)
        out.append(f"{label:<11} cached={str(r.cached):<5} {r.text}")
    return out


def run(order: list[str]) -> str:
    client, tracer, clock = make_stack(order)
    lines = [" -> ".join(layers(client))]
    lines += session(client)
    llm = innermost(client)
    cache = find(client, Caching)
    lines.append(f"model calls: {len(llm.calls)}   slept: {clock.sleeps}   "
                 f"cache hits/misses/skipped: {cache.hits}/{cache.misses}/{cache.skipped}")
    lines.append("trace:")
    lines += ["  " + line for line in tracer.tree().splitlines()]
    return "\n".join(lines)


def main() -> None:
    print("== tracing outside: one span per call the app makes")
    print(run(["tracing", "caching", "retrying"]))
    print()
    print("== tracing inside: one span per call that reaches the model")
    print(run(["caching", "retrying", "tracing"]))


if __name__ == "__main__":
    main()
