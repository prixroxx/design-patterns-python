"""The far side: a model provider's API, faked, and a small client that sends to it.

Nothing here is a pattern. It's what the requests in this folder are built *for*. The provider
checks a payload the way real ones do: one problem at a time, at send time, with an HTTP 400.
Its model is scripted, so the tests say exactly what happened, and time is a FakeClock, so a
93-second retry storm costs no real seconds.

The provider and its three models are made up. The rules are the kind every provider has:
a limit on output tokens per model, a context window, a range for temperature, at most four
stop sequences, a forced tool that has to exist, a JSON schema that has to be there.
"""
from __future__ import annotations

import json
import math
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


@dataclass(frozen=True)
class ModelInfo:
    """What the provider's docs say about a model. The builder reads this table too."""

    context: int  # tokens: prompt plus output
    max_output: int  # the most max_tokens may be
    tools: bool  # can it call tools?
    json_schema: bool  # can it be held to a JSON schema?


MODELS = {
    "tiny": ModelInfo(context=4_000, max_output=1_024, tools=False, json_schema=False),
    "small": ModelInfo(context=8_000, max_output=2_048, tools=True, json_schema=True),
    "large": ModelInfo(context=32_000, max_output=8_192, tools=True, json_schema=True),
}

MAX_STOP = 4


def estimate_tokens(text: str) -> int:
    """About four characters a token, which is the usual rule of thumb for English. Real code
    should ask the provider's tokenizer; this is close enough to budget with, and it's the same
    estimate on both sides of the line here, so the tests can be exact."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def payload_tokens(payload: dict) -> int:
    """The prompt's size as the provider counts it: system, messages, tool definitions, schema."""
    n = estimate_tokens(payload.get("system", ""))
    n += sum(estimate_tokens(m["content"]) + 3 for m in payload.get("messages", []))
    for t in payload.get("tools", []):
        n += estimate_tokens(json.dumps(t, sort_keys=True))
    fmt = payload.get("response_format")
    if fmt and fmt.get("schema"):
        n += estimate_tokens(json.dumps(fmt["schema"], sort_keys=True))
    return n


class BadRequest(Exception):
    """HTTP 400. The provider read the payload and said no, naming the first thing it didn't like."""


class Timeout(Exception):
    """The client gave up waiting for one attempt."""


class GaveUp(Exception):
    """The client used every retry and still has no reply."""

    def __init__(self, attempts: int, seconds: float) -> None:
        super().__init__(f"gave up after {attempts} attempts and {seconds:.2f}s")
        self.attempts, self.seconds = attempts, seconds


@dataclass(frozen=True)
class Reply:
    kind: str  # "text" or "tool_call"
    text: str = ""
    tool: str = ""
    arguments: tuple = ()  # (name, value) pairs, so the reply stays frozen
    prompt_tokens: int = 0
    output_tokens: int = 0

    def args(self) -> dict:
        return dict(self.arguments)

    def json(self) -> dict:
        return json.loads(self.text)


def check(payload: dict) -> list[str]:
    """Every rule the provider enforces, in the order it checks them. The provider only ever
    reports the first; the builder's build() reports them all."""
    problems = []
    model = MODELS.get(payload.get("model"))
    if model is None:
        return [f"model: unknown model {payload.get('model')!r}"]
    msgs = payload.get("messages", [])
    if not msgs or msgs[0]["role"] != "user":
        problems.append("messages: the first message must be from the user")
    mt = payload.get("max_tokens")
    if not isinstance(mt, int) or mt < 1:
        problems.append("max_tokens: required, a whole number of at least 1")
    elif mt > model.max_output:
        problems.append(f"max_tokens: {mt} is more than {payload['model']} allows ({model.max_output})")
    t = payload.get("temperature")
    if t is not None and not 0 <= t <= 2:
        problems.append(f"temperature: {t} is outside 0 to 2")
    p = payload.get("top_p")
    if p is not None and not 0 < p <= 1:
        problems.append(f"top_p: {p} is outside 0 to 1")
    if len(payload.get("stop", [])) > MAX_STOP:
        problems.append(f"stop: at most {MAX_STOP} sequences")
    tools = payload.get("tools", [])
    if tools and not model.tools:
        problems.append(f"tools: {payload['model']} can't call tools")
    choice = payload.get("tool_choice")
    if choice and choice["type"] in ("any", "tool") and not tools:
        problems.append("tool_choice: a tool is required but no tools were given")
    if choice and choice["type"] == "tool" and tools and choice["name"] not in {x["name"] for x in tools}:
        problems.append(f"tool_choice: no tool called {choice['name']!r}")
    fmt = payload.get("response_format")
    if fmt and fmt["type"] == "json_schema":
        if not model.json_schema:
            problems.append(f"response_format: {payload['model']} can't follow a JSON schema")
        if not fmt.get("schema"):
            problems.append("response_format: json_schema needs a schema")
    if isinstance(mt, int) and payload_tokens(payload) + mt > model.context:
        problems.append(f"context: prompt ({payload_tokens(payload)}) plus max_tokens ({mt}) is more than {model.context}")
    return problems


@dataclass
class Provider:
    """The provider's side of the line. `send` takes the JSON payload, checks it, and answers
    after a delay that grows with max_tokens (one second, plus a hundredth of a second per
    token it might write), because a bigger reply takes longer to make.

    The scripted model is lazy on purpose: given tools and tool_choice "auto", it answers from
    memory instead of calling one. Real models do that too, sometimes, and it's why forcing a
    tool exists."""

    clock: FakeClock = field(default_factory=FakeClock)
    received: list = field(default_factory=list)  # every payload, as sent
    refused: list = field(default_factory=list)  # (payload, reason) for every 400

    @staticmethod
    def latency(payload: dict) -> float:
        return 1.0 + 0.01 * int(payload.get("max_tokens") or 0)

    def send(self, payload: dict, timeout: float) -> Reply:
        payload = json.loads(json.dumps(payload))  # what crosses the wire is a copy
        self.received.append(payload)
        problems = check(payload)
        if problems:
            self.clock.sleep(0.2)
            self.refused.append((payload, problems[0]))
            raise BadRequest(f"400: {problems[0]}")
        wait = self.latency(payload)
        if wait > timeout:
            self.clock.sleep(timeout)
            raise Timeout(f"no reply in {timeout:g}s")
        self.clock.sleep(wait)
        return scripted_reply(payload)


@dataclass
class Client:
    """Sends a request with its own timeout and retries. Retries on timeouts only, with a backoff
    that doubles from a quarter of a second up to four. A 400 is never retried: the same payload
    will be refused the same way."""

    provider: Provider

    def send(self, request) -> Reply:
        clock = self.provider.clock
        start = clock.now()
        attempts = 0
        for attempt in range(request.retries + 1):
            attempts += 1
            try:
                return self.provider.send(request.to_payload(), timeout=request.timeout)
            except Timeout:
                if attempt < request.retries:
                    clock.sleep(min(0.25 * 2 ** attempt, 4.0))
        raise GaveUp(attempts, clock.now() - start)


# ---------------------------------------------------------------- the scripted model

ORDER = re.compile(r"#\s?(\d{4,})")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _last_user(payload: dict) -> str:
    return next((m["content"] for m in reversed(payload["messages"]) if m["role"] == "user"), "")


def scripted_json(schema: dict, text: str) -> dict:
    """Fill a flat object schema from the text, the way a model would, minus the model."""
    out = {}
    low = text.lower()
    for name, prop in schema.get("properties", {}).items():
        kind = prop.get("type")
        if "enum" in prop:
            out[name] = next((v for v in prop["enum"] if v in low), prop["enum"][-1])
        elif name.endswith("_id") or name == "order":
            m = ORDER.search(text)
            out[name] = m.group(1) if m else ""
        elif name == "email":
            m = EMAIL.search(text)
            out[name] = m.group(0) if m else ""
        elif kind in ("integer", "number"):
            m = re.search(r"\b(\d+)\b", text)
            out[name] = int(m.group(1)) if m else 0
        else:
            out[name] = ""
    return out


def scripted_reply(payload: dict) -> Reply:
    text = _last_user(payload)
    prompt = payload_tokens(payload)
    last = payload["messages"][-1]
    if last["role"] == "tool":  # a tool answered: say what it said
        said = last["content"].split("] ", 1)[-1]
        reply = f"Thanks for waiting. Your order {said}."
        return Reply("text", text=reply, prompt_tokens=prompt, output_tokens=estimate_tokens(reply))
    choice = (payload.get("tool_choice") or {"type": "auto"})["type"]
    tools = payload.get("tools", [])
    if tools and choice in ("any", "tool"):
        name = payload["tool_choice"].get("name") or tools[0]["name"]
        m = ORDER.search(text)
        args = (("order_id", m.group(1) if m else ""),)
        return Reply("tool_call", tool=name, arguments=args, prompt_tokens=prompt, output_tokens=12)
    fmt = payload.get("response_format")
    if fmt and fmt["type"] == "json_schema":
        body = json.dumps(scripted_json(fmt["schema"], text))
        return Reply("text", text=body, prompt_tokens=prompt, output_tokens=estimate_tokens(body))
    if tools:  # tools offered, choice left to the model: it guesses
        guess = "It should be with you in two to three days."
        return Reply("text", text=guess, prompt_tokens=prompt, output_tokens=estimate_tokens(guess))
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    reply = f"In short: {first}"
    return Reply("text", text=reply, prompt_tokens=prompt, output_tokens=estimate_tokens(reply))
