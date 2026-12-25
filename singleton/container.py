"""A composition root: the one place that decides what's real, and passes it to what needs it.

    app = build_app(Settings.from_env(os.environ), Provider())   # main() does this once
    app.assistant.answer("Where's my order?", tenant="layerbylayer")

Every dependency is a constructor argument, so a test builds its own App with fakes and throws it
away. Nothing is global, so nothing leaks into the next test. "One" is now a decision made here,
in code you can read: one Settings per app, one client per tenant, one embedder per app.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol

from .provider import Embedder, ModelClient, Provider
from .settings import Settings


class EmbedderLike(Protocol):
    def embed(self, text: str) -> list[float]: ...


class TenantClients:
    """One ModelClient per tenant, each with that tenant's key, made on first use and shared after.
    The registry the singleton was pretending not to need."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self._clients: dict[str, ModelClient] = {}
        self._lock = threading.Lock()

    def for_tenant(self, tenant: str) -> ModelClient:
        client = self._clients.get(tenant)
        if client is None:
            with self._lock:
                client = self._clients.get(tenant)
                if client is None:  # checked again under the lock, so a burst makes one per tenant
                    client = ModelClient(self.provider, self.provider.key_for(tenant))
                    self._clients[tenant] = client
        return client

    def __len__(self) -> int:
        return len(self._clients)

    def close(self) -> None:
        with self._lock:
            for c in self._clients.values():
                c.close()
            self._clients.clear()


@dataclass
class Assistant:
    """Everything it needs is in its constructor. Read the signature and you know what it touches."""

    settings: Settings
    clients: TenantClients
    embedder: EmbedderLike

    def answer(self, question: str, *, tenant: str) -> str:
        self.embedder.embed(question)
        return self.clients.for_tenant(tenant).complete(f"[{self.settings.model}] {question}")


@dataclass
class App:
    settings: Settings
    provider: Provider
    clients: TenantClients
    assistant: Assistant
    closed: bool = field(default=False)

    def close(self) -> None:
        self.clients.close()
        self.closed = True

    def __enter__(self) -> App:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def build_app(settings: Settings | None = None, provider: Provider | None = None, *,
              embedder: EmbedderLike | None = None) -> App:
    """The composition root. Production calls it once, at start-up (after any fork); each test
    calls it for itself, with fakes."""
    settings = settings or Settings()
    provider = provider or Provider()
    clients = TenantClients(provider)
    assistant = Assistant(settings, clients, embedder or Embedder())
    return App(settings, provider, clients, assistant)
