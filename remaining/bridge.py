"""Bridge: what a model call means, and how it travels, varied separately.

Two things change independently here. One is the provider's wire format (Acme wants a prompt,
Nimbus wants a list of messages). The other is the transport (HTTP, a model in this process, or a
recorded cassette for tests). Without a bridge you write a class for every pair. With one, each side
is its own small hierarchy, and a model *has* a transport instead of *being* one.
"""
from __future__ import annotations

import hashlib
import json
from typing import Callable, Protocol

Server = Callable[[str, dict], dict]


def fake_server(route: str, payload: dict) -> dict:
    """Both providers' endpoints. Each echoes the prompt so tests can see what arrived."""
    if route == "/v1/complete":
        return {"text": f"acme@{payload['temperature']}: {payload['prompt']}"}
    if route == "/v2/chat":
        said = payload["messages"][-1]["content"]
        return {"choices": [{"message": {"role": "assistant", "content": f"nimbus@{payload['temperature']}: {said}"}}]}
    raise KeyError(f"no such route: {route}")


# ------------------------------------------------------------------ the implementor side: transports

class Transport(Protocol):
    name: str

    def send(self, route: str, payload: dict) -> dict: ...


class HttpTransport:
    """Over the network: the payload really becomes JSON and back, and every call costs a round trip."""

    name = "http"

    def __init__(self, server: Server = fake_server, latency: float = 0.25) -> None:
        self.server, self.latency = server, latency
        self.calls, self.seconds = 0, 0.0

    def send(self, route: str, payload: dict) -> dict:
        self.calls += 1
        self.seconds += self.latency
        return json.loads(json.dumps(self.server(route, json.loads(json.dumps(payload)))))


class InProcessTransport:
    """A small model loaded in this process: no network, no JSON, no latency to speak of."""

    name = "in-process"

    def __init__(self, server: Server = fake_server) -> None:
        self.server = server
        self.calls = 0

    def send(self, route: str, payload: dict) -> dict:
        self.calls += 1
        return self.server(route, payload)


class Cassette:
    """Records replies once and replays them in tests. The key is the route and the whole payload,
    so a changed prompt or temperature is a miss, never a stale answer."""

    name = "cassette"

    def __init__(self, inner: Transport | None = None, tape: dict[str, dict] | None = None) -> None:
        self.inner = inner
        self.tape = tape if tape is not None else {}
        self.hits = self.misses = 0

    @staticmethod
    def key(route: str, payload: dict) -> str:
        return hashlib.sha256(json.dumps([route, payload], sort_keys=True).encode()).hexdigest()[:12]

    def send(self, route: str, payload: dict) -> dict:
        k = self.key(route, payload)
        if k in self.tape:
            self.hits += 1
            return self.tape[k]
        if self.inner is None:
            raise LookupError(f"not on the tape: {route} {k} (record it first)")
        self.misses += 1
        self.tape[k] = reply = self.inner.send(route, payload)
        return reply


# ------------------------------------------------------------------ the abstraction side: models

class ChatModel:
    """The abstraction. It knows what a chat call means for its provider; it hands the bytes to
    whatever transport it was given, and never asks which one."""

    route = ""

    def __init__(self, transport: Transport, temperature: float = 0.0) -> None:
        self.transport = transport
        self.temperature = temperature

    def complete(self, prompt: str) -> str:
        return self.decode(self.transport.send(self.route, self.encode(prompt)))

    def encode(self, prompt: str) -> dict:
        raise NotImplementedError

    def decode(self, reply: dict) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(over {self.transport.name})"


class AcmeChat(ChatModel):
    route = "/v1/complete"

    def encode(self, prompt: str) -> dict:
        return {"prompt": prompt, "temperature": self.temperature}

    def decode(self, reply: dict) -> str:
        return reply["text"]


class NimbusChat(ChatModel):
    route = "/v2/chat"

    def encode(self, prompt: str) -> dict:
        return {"messages": [{"role": "user", "content": prompt}], "temperature": self.temperature}

    def decode(self, reply: dict) -> str:
        return reply["choices"][0]["message"]["content"]


MODELS: dict[str, type[ChatModel]] = {"acme": AcmeChat, "nimbus": NimbusChat}
TRANSPORTS: dict[str, Callable[[], Transport]] = {
    "http": HttpTransport,
    "in-process": InProcessTransport,
    "cassette": lambda: Cassette(InProcessTransport()),
}


def make(provider: str, transport: str, temperature: float = 0.0) -> ChatModel:
    """Pick one from each side. Two providers and three transports: five classes, six models."""
    return MODELS[provider](TRANSPORTS[transport](), temperature)


# ------------------------------------------------------------------ before: a class for every pair

class AcmeHttp:
    def __init__(self, temperature=0.0):
        self.temperature, self.calls = temperature, 0

    def complete(self, prompt):
        self.calls += 1
        payload = {"prompt": prompt, "temperature": self.temperature}
        return json.loads(json.dumps(fake_server("/v1/complete", payload)))["text"]


class AcmeCassette:
    def __init__(self, tape, temperature=0.0):
        self.tape, self.temperature = tape, temperature

    def complete(self, prompt):
        payload = {"prompt": prompt, "temperature": self.temperature}
        key = hashlib.sha256(json.dumps(["/v1/complete", payload], sort_keys=True).encode()).hexdigest()[:12]
        if key not in self.tape:
            self.tape[key] = fake_server("/v1/complete", payload)
        return self.tape[key]["text"]


class NimbusHttp:
    def __init__(self, temperature=0.0):
        self.temperature, self.calls = temperature, 0

    def complete(self, prompt):
        self.calls += 1
        payload = {"messages": [{"role": "user", "content": prompt}], "temperature": self.temperature}
        return json.loads(json.dumps(fake_server("/v2/chat", payload)))["choices"][0]["message"]["content"]


class NimbusCassette:
    """Copied from AcmeCassette in a hurry. The key is the prompt alone."""

    def __init__(self, tape, temperature=0.0):
        self.tape, self.temperature = tape, temperature

    def complete(self, prompt):
        payload = {"messages": [{"role": "user", "content": prompt}], "temperature": self.temperature}
        key = hashlib.sha256(prompt.encode()).hexdigest()[:12]
        if key not in self.tape:
            self.tape[key] = fake_server("/v2/chat", payload)
        return self.tape[key]["choices"][0]["message"]["content"]
