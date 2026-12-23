"""The decorators: each one is an LLMClient that holds another LLMClient.

    ClientDecorator   passes every call through unchanged; the base the others build on
    Retrying          tries again on transient errors, with backoff, jitter and Retry-After
    Caching           answers repeated deterministic requests without calling the model
    Tracing           records a timed span per call, nested when layers are stacked

None of them knows what it's wrapping: the real client, another decorator, or a fake in a test.
That's the whole trick. Stack them in any order with any subset, and each stays twenty lines.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterator, MutableMapping

from .llm import LLMClient, Request, Response, TransientError


# ---------------------------------------------------------------- the base decorator

class ClientDecorator:
    """Holds an inner client and forwards to it. A subclass overrides only what it changes.

    `complete` is forwarded explicitly, because it's the interface. Everything else (a
    `count_tokens`, a `stream`, a `name`) is forwarded by `__getattr__`, which Python only
    calls when normal lookup fails. That keeps the wrapper honest about the rest of the
    client's surface, but it also means a method the decorator didn't think about goes
    straight past it. See the "forwarding trap" in the post.
    """

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner

    def complete(self, request: Request) -> Response:
        return self.inner.complete(request)

    def __getattr__(self, name: str) -> Any:
        if name == "inner":  # not set yet (copy, pickle): don't recurse forever
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.inner!r})"


# ---------------------------------------------------------------- retrying

class Retrying(ClientDecorator):
    """Tries again when the inner client raises one of `retry_on`. Anything else goes straight up.

    The wait doubles each time (`base_delay`, then 2x, 4x, capped at `max_delay`), with jitter
    so a hundred clients that failed together don't all come back together. If the error says
    how long to wait (a Retry-After header on a 429), that wins.
    `sleep` and `jitter` are parameters so tests and demos don't actually wait.
    """

    def __init__(
        self,
        inner: LLMClient,
        attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        retry_on: tuple[type[BaseException], ...] = (TransientError,),
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        super().__init__(inner)
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self.attempts, self.base_delay, self.max_delay = attempts, base_delay, max_delay
        self.retry_on, self.sleep, self.jitter = retry_on, sleep, jitter

    def delay(self, attempt: int, error: BaseException) -> float:
        """How long to wait after failed attempt number `attempt` (counting from 1)."""
        retry_after = getattr(error, "retry_after", None)
        if retry_after is not None:
            return min(float(retry_after), self.max_delay)
        ceiling = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return ceiling * (0.5 + 0.5 * self.jitter())  # "equal jitter": between half and all of it

    def complete(self, request: Request) -> Response:
        for attempt in range(1, self.attempts + 1):
            try:
                return self.inner.complete(request)
            except self.retry_on as error:
                if attempt == self.attempts:
                    raise
                self.sleep(self.delay(attempt, error))
        raise AssertionError("unreachable")

    def stream(self, request: Request) -> Iterator[str]:
        """Retry a stream only while nothing has been sent on. After the first piece, the caller
        has already shown it to someone, and starting again would print the answer twice."""
        for attempt in range(1, self.attempts + 1):
            sent = False
            try:
                for piece in self.inner.stream(request):
                    sent = True
                    yield piece
                return
            except self.retry_on as error:
                if sent or attempt == self.attempts:
                    raise
                self.sleep(self.delay(attempt, error))


# ---------------------------------------------------------------- caching

def request_key(request: Request) -> str:
    """A cache key from every field of the request, so a different model or temperature misses."""
    payload = json.dumps(asdict(request), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Caching(ClientDecorator):
    """Answers a request it has seen before without calling the inner client.

    - The key covers the whole request (see `request_key`), not just the prompt.
    - Only deterministic requests are cached by default (temperature 0). If you asked for
      variety, a cache that always returns the first answer is quietly ignoring you.
    - Errors aren't cached: an exception goes up before anything is stored.
    - `store` is any MutableMapping, so a dict in tests and something shared in production.
    - Hits come back with `cached=True`, so layers outside can tell.
    """

    def __init__(
        self,
        inner: LLMClient,
        store: MutableMapping[str, Response] | None = None,
        key: Callable[[Request], str] = request_key,
        only_deterministic: bool = True,
    ) -> None:
        super().__init__(inner)
        self.store = {} if store is None else store
        self.key, self.only_deterministic = key, only_deterministic
        self.hits = self.misses = self.skipped = 0

    def complete(self, request: Request) -> Response:
        if self.only_deterministic and request.temperature > 0:
            self.skipped += 1
            return self.inner.complete(request)
        k = self.key(request)
        if k in self.store:
            self.hits += 1
            return replace(self.store[k], cached=True)
        self.misses += 1
        response = self.inner.complete(request)
        self.store[k] = response
        return response


# ---------------------------------------------------------------- tracing

@dataclass
class Span:
    name: str
    depth: int
    start: float
    end: float | None = None
    status: str = "ok"
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def ms(self) -> float:
        return 0.0 if self.end is None else (self.end - self.start) * 1000


class Tracer:
    """Collects spans. It keeps a stack of open spans, so nested Tracing layers make a tree."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.spans: list[Span] = []
        self._open: list[Span] = []

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        s = Span(name, len(self._open), self.clock(), attrs=dict(attrs))
        self.spans.append(s)
        self._open.append(s)
        try:
            yield s
        except GeneratorExit:  # a stream whose reader stopped early
            s.status = "stopped early"
            raise
        except BaseException as error:
            s.status = f"error: {type(error).__name__}"
            raise
        finally:
            self._open.pop()
            s.end = self.clock()

    def tree(self) -> str:
        lines = []
        for s in self.spans:
            extra = " ".join(f"{k}={v}" for k, v in s.attrs.items())
            lines.append(f"{'  ' * s.depth}{s.name}  {s.ms:.0f} ms  {s.status}  {extra}".rstrip())
        return "\n".join(lines)


class Tracing(ClientDecorator):
    """Records one span per call: how long it took, whether it failed, what it cost."""

    def __init__(self, inner: LLMClient, tracer: Tracer, name: str = "llm.complete") -> None:
        super().__init__(inner)
        self.tracer, self.name = tracer, name

    def complete(self, request: Request) -> Response:
        with self.tracer.span(self.name, model=request.model) as span:
            response = self.inner.complete(request)
            span.attrs.update(cached=response.cached, tokens=response.input_tokens + response.output_tokens)
            return response

    def stream(self, request: Request) -> Iterator[str]:
        """The span stays open while the caller reads the stream, and closes when it ends,
        fails, or the caller stops early (closing the generator runs the `finally`)."""
        pieces = 0
        with self.tracer.span(f"{self.name}.stream", model=request.model) as span:
            try:
                for piece in self.inner.stream(request):
                    pieces += 1
                    yield piece
            finally:
                span.attrs["pieces"] = pieces
