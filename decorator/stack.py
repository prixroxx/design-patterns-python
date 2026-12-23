"""Building a stack of decorators from config, and looking inside one.

`build(llm, ["tracing", "caching", "retrying"])` reads outermost first, the way a request
travels: it meets Tracing, then Caching, then Retrying, then the model. The list is reversed
while wrapping, because the innermost layer has to exist before anything can wrap it.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, TypeVar

from .decorators import Caching, ClientDecorator, Retrying, Tracing
from .llm import LLMClient

LAYERS: dict[str, Callable[..., ClientDecorator]] = {
    "tracing": Tracing,
    "caching": Caching,
    "retrying": Retrying,
}

Spec = str | tuple[str, dict[str, Any]]


def build(llm: LLMClient, layers: Iterable[Spec], registry: dict[str, Callable[..., ClientDecorator]] = LAYERS) -> LLMClient:
    """Wrap `llm` in the named layers, outermost first. A layer is a name, or (name, options)."""
    client = llm
    for spec in reversed(list(layers)):
        name, options = (spec, {}) if isinstance(spec, str) else spec
        if name not in registry:
            raise KeyError(f"unknown layer {name!r}; known: {', '.join(sorted(registry))}")
        client = registry[name](client, **options)
    return client


def layers(client: Any) -> list[str]:
    """The stack from the outside in, by class name, ending with the real client."""
    names = []
    while isinstance(client, ClientDecorator):
        names.append(type(client).__name__)
        client = client.inner
    names.append(type(client).__name__)
    return names


T = TypeVar("T")


def find(client: Any, kind: type[T]) -> T | None:
    """The outermost layer of type `kind`, or None. Handy for reading a cache's hit count."""
    while True:
        if isinstance(client, kind):
            return client
        if not isinstance(client, ClientDecorator):
            return None
        client = client.inner


def innermost(client: Any) -> Any:
    """The real client at the bottom of the stack."""
    while isinstance(client, ClientDecorator):
        client = client.inner
    return client
