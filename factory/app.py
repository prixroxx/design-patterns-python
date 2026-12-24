"""Factory Method: the base class does the work, and leaves one decision, which class to create,
to its subclasses.

`RagApp` knows how to ingest documents and answer a question. It doesn't know which model,
embedder or store to use; it calls `self.create_model()` and friends, and a subclass decides.
That's the whole pattern, and for one product it's often all you need.

The trouble starts when there are several products that must match, and several reasons to
subclass. See the end of this file, and stacks.py for where it goes next.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import Mapping

from .parts import (
    ChatModel,
    Embedder,
    FakeCloud,
    HashEmbedder,
    HostedChat,
    HostedEmbedder,
    HostedIndex,
    InMemoryStore,
    LocalModel,
    Space,
    VectorStore,
)
from .rag import Answer, answer, ingest


class RagApp(ABC):
    """The creator. `ingest` and `ask` are the real logic; the create_* methods are the factory methods."""

    style = "plain"

    # ---- the factory methods: subclasses decide
    @abstractmethod
    def create_model(self) -> ChatModel: ...

    @abstractmethod
    def create_embedder(self) -> Embedder: ...

    @abstractmethod
    def create_store(self, space: Space) -> VectorStore: ...

    # ---- the parts, made the first time they're needed (see EagerRagApp for why not in __init__)
    @cached_property
    def model(self) -> ChatModel:
        return self.create_model()

    @cached_property
    def embedder(self) -> Embedder:
        return self.create_embedder()

    @cached_property
    def store(self) -> VectorStore:
        return self.create_store(self.embedder.space)

    # ---- the logic, which never names a concrete class
    def ingest(self, docs: Mapping[str, str]) -> int:
        return ingest(self.embedder, self.store, docs)

    def ask(self, question: str) -> Answer:
        return answer(self.model, self.embedder, self.store, question, style=self.style)


class LocalRagApp(RagApp):
    def create_model(self) -> ChatModel:
        return LocalModel()

    def create_embedder(self) -> Embedder:
        return HashEmbedder(Space("local-hash", 384))

    def create_store(self, space: Space) -> VectorStore:
        return InMemoryStore(space, "local")


class CloudRagApp(RagApp):
    def __init__(self, cloud: FakeCloud, api_key: str) -> None:
        self.cloud, self.api_key = cloud, api_key

    def create_model(self) -> ChatModel:
        return HostedChat(self.cloud, self.api_key)

    def create_embedder(self) -> Embedder:
        return HostedEmbedder(self.cloud, self.api_key, "embed-v1")

    def create_store(self, space: Space) -> VectorStore:
        return HostedIndex.open(self.cloud, self.api_key, "docs", space)


# ---------------------------------------------------------------- the classic trap

class EagerRagApp(ABC):
    """The usual first version: the base __init__ calls the factory methods straight away."""

    def __init__(self) -> None:
        self.model = self.create_model()
        self.embedder = self.create_embedder()
        self.store = self.create_store(self.embedder.space)

    @abstractmethod
    def create_model(self) -> ChatModel: ...

    @abstractmethod
    def create_embedder(self) -> Embedder: ...

    @abstractmethod
    def create_store(self, space: Space) -> VectorStore: ...


class EagerCloudApp(EagerRagApp):
    """Sets what its factory methods need *after* calling super().__init__(), which runs them.
    Constructing one raises AttributeError: 'EagerCloudApp' object has no attribute 'cloud'."""

    def __init__(self, cloud: FakeCloud, api_key: str) -> None:
        super().__init__()  # runs create_model(), which needs self.cloud...
        self.cloud, self.api_key = cloud, api_key  # ...which is set one line too late

    def create_model(self) -> ChatModel:
        return HostedChat(self.cloud, self.api_key)

    def create_embedder(self) -> Embedder:
        return HostedEmbedder(self.cloud, self.api_key, "embed-v1")

    def create_store(self, space: Space) -> VectorStore:
        return HostedIndex.open(self.cloud, self.api_key, "docs", space)


# ---------------------------------------------------------------- where Factory Method stops scaling

class ConciseLocalRagApp(LocalRagApp):
    """A second reason to subclass (answer style) multiplies with the first (environment):
    ConciseLocalRagApp, ConciseCloudRagApp, ConciseTestRagApp... and nothing stops a subclass
    from overriding create_embedder without create_store, which is the mismatch from before.py."""

    style = "concise"
