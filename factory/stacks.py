"""Abstract Factory: one object that makes a whole matched set of parts.

`StackFactory` is the abstract factory: it says what a family contains (a model, an embedder, a
store and a reranker) without saying which classes. Each concrete factory is one family: the
parts for tests, for a laptop, for staging, for production. `build()` makes the set, checks that
its members agree with each other, and hands back a `Stack`.

Choosing the factory is a separate job, done once, from settings: `factory_for(settings)`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, ClassVar

from .parts import (
    AuthError,
    ChatModel,
    EchoModel,
    Embedder,
    FakeCloud,
    HashEmbedder,
    HostedChat,
    HostedEmbedder,
    HostedIndex,
    InMemoryStore,
    KeepOrder,
    LocalModel,
    OverlapReranker,
    Reranker,
    Space,
    VectorStore,
)
from .settings import Settings


class MismatchedStack(RuntimeError):
    """The parts of a stack don't belong together. Raised when the stack is built, not when the
    first user asks a question."""


class UnknownEnvironment(ValueError):
    """No factory is registered for this environment name."""


@dataclass(frozen=True)
class Stack:
    """A matched set of parts, and which factory made it."""

    model: ChatModel
    embedder: Embedder
    store: VectorStore
    reranker: Reranker
    built_by: str

    def describe(self) -> str:
        return f"{self.built_by}: {self.model!r} + {self.embedder!r} + {self.store!r} + {self.reranker!r}"


def check_matched(embedder: Embedder, store: VectorStore, family: str) -> None:
    """The rule a family exists to keep: the store's vectors and the embedder's come from the same model."""
    if embedder.space != store.space:
        raise MismatchedStack(
            f"{family}: index {store.name!r} holds {store.space} vectors, but the embedder makes "
            f"{embedder.space}. Re-embed the documents into a new index, or point this "
            f"environment at the index that matches."
        )


# ---------------------------------------------------------------- the abstract factory

class StackFactory(ABC):
    """What every family provides. Each create_* method is a factory method: a subclass that
    wants a different part overrides that one method and inherits the rest."""

    name: ClassVar[str] = "abstract"

    def __init__(self, settings: Settings | None = None, *, cloud: FakeCloud | None = None) -> None:
        self.settings = settings or Settings(env=self.name)
        self.cloud = cloud if cloud is not None else FakeCloud()

    @abstractmethod
    def create_model(self) -> ChatModel: ...

    @abstractmethod
    def create_embedder(self) -> Embedder: ...

    @abstractmethod
    def create_store(self, space: Space) -> VectorStore:
        """`space` is the embedder's. A new store is created with it; an existing one keeps its own."""

    def create_reranker(self) -> Reranker:
        """Added after the first three. A default here means old families didn't all need editing."""
        return KeepOrder()

    def build(self) -> Stack:
        embedder = self.create_embedder()
        store = self.create_store(embedder.space)
        check_matched(embedder, store, self.name)
        return Stack(self.create_model(), embedder, store, self.create_reranker(), self.name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.settings!r})"


# ---------------------------------------------------------------- choosing one: a registry

FACTORIES: dict[str, type[StackFactory]] = {}


def register(env: str) -> Callable[[type[StackFactory]], type[StackFactory]]:
    """Class decorator: `@register("prod")` makes `factory_for` hand out this family for APP_ENV=prod."""

    def add(cls: type[StackFactory]) -> type[StackFactory]:
        if env in FACTORIES:
            raise ValueError(f"environment {env!r} already has a factory: {FACTORIES[env].__name__}")
        cls.name = env
        FACTORIES[env] = cls
        return cls

    return add


def factory_for(settings: Settings, *, cloud: FakeCloud | None = None) -> StackFactory:
    """The one place an environment name turns into a family. An unknown name is an error, not production."""
    try:
        cls = FACTORIES[settings.env]
    except KeyError:
        raise UnknownEnvironment(
            f"no stack for APP_ENV={settings.env!r}; known environments: {', '.join(sorted(FACTORIES))}"
        ) from None
    return cls(settings, cloud=cloud)


# ---------------------------------------------------------------- the families

TEST_SPACE = Space("test-hash", 64)
LOCAL_SPACE = Space("local-hash", 384)


@register("test")
class TestStack(StackFactory):
    """Fast, free, offline, and the same every run. A test can swap the model for a scripted one."""

    __test__ = False  # tell pytest this isn't a test class

    def __init__(self, settings: Settings | None = None, *, cloud: FakeCloud | None = None,
                 model: ChatModel | None = None) -> None:
        super().__init__(settings, cloud=cloud)
        self._model = model

    def create_model(self) -> ChatModel:
        return self._model or EchoModel()

    def create_embedder(self) -> Embedder:
        return HashEmbedder(TEST_SPACE)

    def create_store(self, space: Space) -> VectorStore:
        return InMemoryStore(space, "test")


@register("dev")
class LocalStack(StackFactory):
    """Everything on your laptop. No key, no bill, no network."""

    def create_model(self) -> ChatModel:
        return LocalModel()

    def create_embedder(self) -> Embedder:
        return HashEmbedder(LOCAL_SPACE)

    def create_store(self, space: Space) -> VectorStore:
        return InMemoryStore(space, "local")


@register("prod")
class CloudStack(StackFactory):
    """The provider's model, embedder, index and reranker, all with the same key."""

    def __init__(self, settings: Settings | None = None, *, cloud: FakeCloud | None = None) -> None:
        super().__init__(settings, cloud=cloud)
        if not self.settings.api_key:  # fail at startup, not at the first question
            raise AuthError(f"{self.name}: LLM_API_KEY is not set")

    def create_model(self) -> ChatModel:
        return HostedChat(self.cloud, self.settings.api_key, self.settings.chat_model)

    def create_embedder(self) -> Embedder:
        return HostedEmbedder(self.cloud, self.settings.api_key, self.settings.embed_model)

    def create_store(self, space: Space) -> VectorStore:
        return HostedIndex.open(self.cloud, self.settings.api_key, self.settings.index, space)

    def create_reranker(self) -> Reranker:
        return OverlapReranker(self.cloud, self.settings.api_key)


@register("staging")
class StagingStack(CloudStack):
    """Production's family with two members swapped: a cheaper model and its own index.
    Two overridden factory methods; everything else, the checks included, is inherited."""

    def create_model(self) -> ChatModel:
        return HostedChat(self.cloud, self.settings.api_key, "hosted-small")

    def create_store(self, space: Space) -> VectorStore:
        return HostedIndex.open(self.cloud, self.settings.api_key, f"{self.settings.index}-staging", space)


def build_stack(settings: Settings | None = None, *, cloud: FakeCloud | None = None) -> Stack:
    """Settings in, matched stack out. What the app's startup code calls."""
    return factory_for(settings or Settings.from_env(), cloud=cloud).build()
