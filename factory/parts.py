"""The products: a chat model, an embedder, a vector store and a reranker, and fakes of each.

A RAG assistant needs all four, and three of them have to agree with each other: the store holds
vectors that one particular embedding model made, so the embedder that turns questions into
vectors at query time has to be that same model. That agreement is what the factories in
stacks.py exist to guarantee.

Nothing here touches a network. The "hosted" classes stand in for a cloud provider's services:
they check an API key, log every request on a FakeCloud, and the index they open outlives the
object that opened it, the way a real hosted index does.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence, runtime_checkable

Vector = list[float]


# ---------------------------------------------------------------- what "matched" means

@dataclass(frozen=True)
class Space:
    """Which embedding model made a vector, and how long the vector is.

    Two vectors are only comparable if they come from the same space. The same length isn't
    enough: embed-v1 and embed-v2 both make 1024 numbers, and they mean different things."""

    model: str
    dim: int

    def __str__(self) -> str:
        return f"{self.model}/{self.dim}"


class DimensionMismatch(ValueError):
    """A vector of the wrong length reached a store. Real vector databases raise this too."""


class AuthError(RuntimeError):
    """A hosted service was called without a usable API key."""


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    score: float


# ---------------------------------------------------------------- the four product interfaces

@runtime_checkable
class ChatModel(Protocol):
    name: str

    def generate(self, prompt: str) -> str: ...


@runtime_checkable
class Embedder(Protocol):
    space: Space

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...


@runtime_checkable
class VectorStore(Protocol):
    name: str
    space: Space

    def add(self, ids: Sequence[str], vectors: Sequence[Vector], texts: Sequence[str]) -> None: ...

    def search(self, vector: Vector, k: int = 3) -> list[Hit]: ...

    def __len__(self) -> int: ...


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]: ...


# ---------------------------------------------------------------- chat models

def context_lines(prompt: str) -> list[str]:
    """The '- ' lines under 'Context:' in a prompt built by rag.build_prompt."""
    lines, inside = [], False
    for line in prompt.splitlines():
        if line.startswith("Context:"):
            inside = True
        elif line.startswith("Question:"):
            inside = False
        elif inside and line.startswith("- "):
            lines.append(line[2:])
    return lines


class EchoModel:
    """A model with no model in it: answers with the best passage it was given. Instant, free,
    deterministic. Good for tests, and for checking that retrieval found the right thing."""

    def __init__(self, name: str = "echo") -> None:
        self.name = name
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        found = context_lines(prompt)
        return f"[{self.name}] {found[0] if found else 'I could not find that in the documents.'}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class LocalModel(EchoModel):
    """Stands in for a small model running on your laptop (llama.cpp, Ollama and so on)."""

    def __init__(self, name: str = "local-small") -> None:
        super().__init__(name)


class ScriptedModel:
    """Replies from a list, in order. For tests that care about what the model says, not what it's given."""

    def __init__(self, replies: Iterable[str], name: str = "scripted") -> None:
        self.name = name
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


# ---------------------------------------------------------------- embedders

WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an and are at be for how i if in is it of on or should so the to what when with".split())


def words(text: str) -> list[str]:
    """Lower-case words, minus the little ones that every text shares."""
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


class HashEmbedder:
    """A bag-of-words embedder: each word is hashed to a slot and a sign, then the vector is
    normalised. It's a real embedder in the sense that matters here: texts that share words get
    similar vectors. And, like a real one, two HashEmbedders with different model names put the
    same word in different slots, so their vectors can't be compared, even at the same length."""

    def __init__(self, space: Space) -> None:
        self.space = space
        self.calls = 0

    def _slot(self, word: str) -> tuple[int, float]:
        digest = hashlib.blake2b(f"{self.space.model}:{word}".encode(), digest_size=8).digest()
        n = int.from_bytes(digest, "big")
        return n % self.space.dim, (1.0 if n >> 63 else -1.0)

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += 1
        out = []
        for text in texts:
            v = [0.0] * self.space.dim
            for w in words(text):
                slot, sign = self._slot(w)
                v[slot] += sign
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.space})"


# ---------------------------------------------------------------- stores

def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class InMemoryStore:
    """A list of rows and a brute-force search. Like a real store, it checks the length of every
    vector it's given, and like a real store, that's all it can check."""

    def __init__(self, space: Space, name: str = "memory") -> None:
        self.name = name
        self.space = space
        self.rows: list[tuple[str, Vector, str]] = []

    def _check(self, vector: Vector) -> None:
        if len(vector) != self.space.dim:
            raise DimensionMismatch(f"index {self.name!r} expects {self.space.dim} numbers per vector, got {len(vector)}")

    def add(self, ids: Sequence[str], vectors: Sequence[Vector], texts: Sequence[str]) -> None:
        for v in vectors:
            self._check(v)
        self.rows.extend(zip(ids, vectors, texts, strict=True))

    def search(self, vector: Vector, k: int = 3) -> list[Hit]:
        self._check(vector)
        scored = [Hit(i, t, round(dot(vector, v), 4)) for i, v, t in self.rows]
        return sorted(scored, key=lambda h: -h.score)[:k]

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, {self.space})"


# ---------------------------------------------------------------- the pretend cloud

@dataclass
class FakeCloud:
    """The provider's side of things: the indexes that exist, and a log of every request.

    An index here outlives any object that opens it, which is the point: in production, the
    index was built last month, by a different process, maybe with a different embedder."""

    indexes: dict[str, InMemoryStore] = field(default_factory=dict)
    requests: list[str] = field(default_factory=list)

    def call(self, api_key: str | None, what: str) -> None:
        if not api_key:
            raise AuthError(f"{what}: no API key")
        self.requests.append(what)


class HostedChat(EchoModel):
    def __init__(self, cloud: FakeCloud, api_key: str | None, name: str = "hosted-large") -> None:
        super().__init__(name)
        self.cloud, self.api_key = cloud, api_key

    def generate(self, prompt: str) -> str:
        self.cloud.call(self.api_key, f"chat {self.name}")
        return super().generate(prompt)


# Hosted embedding models and the length of the vectors each makes. embed-v1 and embed-v2 are
# the same length on purpose: upgrading between them is the mistake no length check can see.
EMBED_MODELS = {"embed-v1": 1024, "embed-v2": 1024, "embed-small": 256}


class HostedEmbedder(HashEmbedder):
    def __init__(self, cloud: FakeCloud, api_key: str | None, model: str = "embed-v1") -> None:
        if model not in EMBED_MODELS:
            raise ValueError(f"unknown embedding model {model!r}; choose from {sorted(EMBED_MODELS)}")
        super().__init__(Space(model, EMBED_MODELS[model]))
        self.cloud, self.api_key = cloud, api_key

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.cloud.call(self.api_key, f"embed {self.space.model} x{len(texts)}")
        return super().embed(texts)


class HostedIndex:
    """A handle on an index that lives in the cloud. `open` gives you the existing index if there
    is one, with the space it was created with, or creates it with the space you pass."""

    def __init__(self, cloud: FakeCloud, api_key: str | None, data: InMemoryStore) -> None:
        self.cloud, self.api_key, self._data = cloud, api_key, data

    @classmethod
    def open(cls, cloud: FakeCloud, api_key: str | None, name: str, space: Space) -> "HostedIndex":
        cloud.call(api_key, f"open index {name}")
        if name not in cloud.indexes:
            cloud.indexes[name] = InMemoryStore(space, name)  # created now, with this space
        return cls(cloud, api_key, cloud.indexes[name])

    @property
    def name(self) -> str:
        return self._data.name

    @property
    def space(self) -> Space:
        return self._data.space  # what the index was created with, not what you asked for

    def add(self, ids, vectors, texts) -> None:
        self.cloud.call(self.api_key, f"upsert {self.name} x{len(ids)}")
        self._data.add(ids, vectors, texts)

    def search(self, vector: Vector, k: int = 3) -> list[Hit]:
        self.cloud.call(self.api_key, f"query {self.name}")
        return self._data.search(vector, k)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, {self.space})"


# ---------------------------------------------------------------- rerankers

class KeepOrder:
    """The reranker you have when you don't have one."""

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        return list(hits)

    def __repr__(self) -> str:
        return "KeepOrder()"


class OverlapReranker:
    """Stands in for a hosted cross-encoder: re-scores hits by how many of the question's words they contain."""

    def __init__(self, cloud: FakeCloud | None = None, api_key: str | None = None) -> None:
        self.cloud, self.api_key = cloud, api_key

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        if self.cloud is not None:
            self.cloud.call(self.api_key, f"rerank x{len(hits)}")
        q = set(words(question))
        return sorted(hits, key=lambda h: (-len(q & set(words(h.text))), -h.score))

    def __repr__(self) -> str:
        return "OverlapReranker()"
