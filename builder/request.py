"""The product: a chat request that can't change once it's built.

`ChatRequest` is a frozen dataclass, and everything inside it is frozen too: tuples instead of
lists, read-only mappings instead of dicts. That matters, because `frozen=True` on its own is
shallow. A frozen dataclass holding a list will still let anyone append to the list, and a
request that two parts of the code share will quietly become two requests' worth of messages.

Nothing here checks whether the request makes sense. That's the builder's job, once it has
seen every step (builder.py). This file only knows how to turn a request into the provider's JSON.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping


def freeze(value: Any) -> Any:
    """Make a JSON-like value immutable all the way down: dicts become read-only mappings, lists become tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def thaw(value: Any) -> Any:
    """The other way: plain dicts and lists again, for json.dumps and for the provider."""
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class Message:
    role: str  # "user", "assistant" or "tool"
    content: str

    def to_json(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Tool:
    """A tool the model may call: a name, what it's for, and a JSON schema for its arguments."""

    name: str
    description: str
    parameters: Mapping = field(default_factory=lambda: freeze({"type": "object", "properties": {}}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", freeze(self.parameters))

    def to_json(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": thaw(self.parameters)}


@dataclass(frozen=True)
class ToolChoice:
    """'auto' (the model decides), 'none' (no tools this time), 'any' (it must call one of
    them) or 'tool' with a name (it must call that one)."""

    type: str = "auto"
    name: str | None = None

    def to_json(self) -> dict:
        return {"type": self.type, "name": self.name} if self.type == "tool" else {"type": self.type}


@dataclass(frozen=True)
class JsonOutput:
    """Hold the reply to a JSON schema. One object, so the schema can't be set without the format."""

    name: str
    schema: Mapping

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema", freeze(self.schema))

    def to_json(self) -> dict:
        return {"type": "json_schema", "name": self.name, "schema": thaw(self.schema)}


@dataclass(frozen=True)
class ChatRequest:
    """One request to the provider, finished. Build one with RequestBuilder, and make a variation
    with RequestBuilder.from_request(), which checks it again. (dataclasses.replace() works too,
    but nothing checks what it makes.)"""

    model: str
    messages: tuple[Message, ...]
    max_tokens: int
    system: str = ""
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    tools: tuple[Tool, ...] = ()
    tool_choice: ToolChoice | None = None
    output: JsonOutput | None = None
    metadata: Mapping = field(default_factory=lambda: MappingProxyType({}))
    # the client's settings: they never go to the provider
    timeout: float = 30.0
    retries: int = 2

    def to_payload(self) -> dict:
        """The provider's JSON, written in one place. Every field that's set goes in; nothing is
        dropped because its value looked unusual."""
        p: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens,
                             "messages": [m.to_json() for m in self.messages]}
        if self.system:
            p["system"] = self.system
        if self.temperature is not None:
            p["temperature"] = self.temperature
        if self.top_p is not None:
            p["top_p"] = self.top_p
        if self.stop:
            p["stop"] = list(self.stop)
        if self.tools:
            p["tools"] = [t.to_json() for t in self.tools]
        if self.tool_choice is not None:
            p["tool_choice"] = self.tool_choice.to_json()
        if self.output is not None:
            p["response_format"] = self.output.to_json()
        if self.metadata:
            p["metadata"] = thaw(self.metadata)
        return p

    def summary(self) -> str:
        """One line for a log: what this request is, without its text."""
        bits = [self.model, f"{len(self.messages)} msg", f"max {self.max_tokens}"]
        if self.temperature is not None:
            bits.append(f"t={self.temperature:g}")
        if self.tools:
            bits.append("tools=" + ",".join(t.name for t in self.tools))
        if self.tool_choice is not None:
            bits.append(f"choice={self.tool_choice.name or self.tool_choice.type}")
        if self.output is not None:
            bits.append(f"json={self.output.name}")
        bits.append(f"timeout {self.timeout:g}s x{self.retries + 1}")
        return " | ".join(bits)

    def __str__(self) -> str:
        return json.dumps(self.to_payload(), indent=2)
