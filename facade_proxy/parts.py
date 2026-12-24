"""The subsystem: the pieces a retrieval-augmented answer is made from.

Each piece is reasonable on its own, and each has knobs. Together they are the thing every caller
used to wire up by hand (see before.py), and the thing the facade in facade.py wires up once.
The embedder and the reranker are deliberately tiny, so the pattern stays visible: a real system
would call an embedding model and a cross-encoder here, and nothing else in the file would change.
"""
from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Protocol

WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an and are be can do does for get how i in is it long many my of on or take the there to what when will with you your".split())


def words(text: str) -> list[str]:
    """Lower-case words without the common ones, with a plural "s" cut off (refunds, refund)."""
    out = []
    for w in WORD.findall(text.lower()):
        if w in STOP:
            continue
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


@dataclass(frozen=True)
class Doc:
    id: str
    tenant: str  # whose document this is: every search must stay inside one tenant
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    tenant: str
    title: str
    text: str
    n: int  # position in the doc, for citations like "returns-policy#2"

    @property
    def ref(self) -> str:
        return f"{self.doc_id}#{self.n}"


def chunk(doc: Doc, max_words: int = 20) -> list[Chunk]:
    """Split on sentences, then pack sentences into chunks of at most `max_words` words.
    (Part 1 of the series is a whole post about choosing this; here one strategy is enough.)"""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.text) if s.strip()]
    out, cur = [], []
    for s in sentences:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return [Chunk(doc.id, doc.tenant, doc.title, text, i + 1) for i, text in enumerate(out)]


class Embedder(Protocol):
    def embed(self, text: str) -> tuple[float, ...]: ...


class HashEmbedder:
    """Bag of words, hashed into `dim` buckets, unit length. Similar words in, similar vectors out.
    Counts calls, so tests can see who embedded what."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.calls = 0

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls += 1
        v = [0.0] * self.dim
        for w in words(text):
            v[zlib.crc32(w.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return tuple(x / norm for x in v)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class MemoryStore:
    """A vector store in a list. `where` filters on metadata before scoring, like the real ones do.
    Leave `where` out and it searches every tenant: that's a feature for an admin tool and a data
    leak for a customer-facing bot, and the store can't tell which one you are."""

    def __init__(self) -> None:
        self.rows: list[tuple[Chunk, tuple[float, ...]]] = []
        self.searches: list[dict] = []

    def add(self, chunks: list[Chunk], vectors: list[tuple[float, ...]]) -> None:
        self.rows.extend(zip(chunks, vectors))

    def search(self, vector: tuple[float, ...], k: int = 4, where: dict | None = None) -> list[Hit]:
        self.searches.append(dict(where or {}))
        hits = []
        for c, v in self.rows:
            if where and any(getattr(c, key) != val for key, val in where.items()):
                continue
            score = sum(a * b for a, b in zip(vector, v))
            if score > 0:
                hits.append(Hit(c, score))
        hits.sort(key=lambda h: (-h.score, h.chunk.ref))
        return hits[:k]


class KeywordReranker:
    """Reorders hits by how many of the question's words each chunk contains, then keeps `keep`.
    A stand-in for a cross-encoder: slower and better than the vector score, so it runs on few hits."""

    def __init__(self, keep: int = 2) -> None:
        self.keep = keep

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        q = set(words(question))
        ranked = sorted(hits, key=lambda h: (-len(q & set(words(h.chunk.text))), -h.score, h.chunk.ref))
        return ranked[: self.keep]


TEMPLATE = """Answer the customer's question using only the sources below.
Cite sources by number, like [1]. If the sources don't answer it, say you don't know.

Sources:
{sources}

Question: {question}
Answer:"""


class PromptBuilder:
    def __init__(self, template: str = TEMPLATE) -> None:
        self.template = template

    def build(self, question: str, hits: list[Hit]) -> str:
        sources = "\n".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(hits, 1))
        return self.template.format(sources=sources or "(none)", question=question)


CITE = re.compile(r"\[(\d+)\]")


def cited(answer: str, hits: list[Hit]) -> tuple[str, ...]:
    """The chunk refs an answer cites, in order, ignoring numbers that don't match a source."""
    out = []
    for n in CITE.findall(answer):
        i = int(n) - 1
        if 0 <= i < len(hits) and hits[i].chunk.ref not in out:
            out.append(hits[i].chunk.ref)
    return tuple(out)


class Model(Protocol):
    """What everything here needs from a model: text in, text out."""

    def complete(self, prompt: str) -> str: ...
