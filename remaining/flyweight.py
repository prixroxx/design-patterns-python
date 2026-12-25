"""Flyweight: share the parts that are the same everywhere, keep only the parts that differ.

A retrieval index holds the same few hundred words thousands of times. Each word's intrinsic state
(its id, its text, its vector) is identical wherever it appears, so there is one `Token` per word,
shared and frozen. Each chunk keeps only its extrinsic state: which tokens, in which order, and
where the chunk came from.
"""
from __future__ import annotations

import hashlib
import re
import tracemalloc
from dataclasses import dataclass

DIM = 32


def vector_for(text: str, dim: int = DIM) -> tuple[float, ...]:
    """A stand-in embedding: the same word always gets the same numbers."""
    raw = hashlib.sha256(text.encode()).digest() * (dim // 32 + 1)
    return tuple(round(b / 255 - 0.5, 4) for b in raw[:dim])


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# ------------------------------------------------------------------ the flyweight and its factory

@dataclass(frozen=True, slots=True)
class Token:
    """Intrinsic state only. Frozen, with a tuple for a vector, so nobody can change it for everyone."""

    id: int
    text: str
    vector: tuple[float, ...]


class Vocab:
    """The flyweight factory: one Token per distinct word, made on first sight and shared after."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self._by_text: dict[str, Token] = {}

    def get(self, text: str) -> Token:
        tok = self._by_text.get(text)
        if tok is None:
            tok = self._by_text[text] = Token(len(self._by_text), text, vector_for(text, self.dim))
        return tok

    def __len__(self) -> int:
        return len(self._by_text)


@dataclass(frozen=True, slots=True)
class Chunk:
    """Extrinsic state: where it came from, and which shared tokens in which order."""

    source: str
    tokens: tuple[Token, ...]

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens)

    def vector(self) -> tuple[float, ...]:
        """Mean of the token vectors, computed on demand from the shared ones."""
        n, dim = len(self.tokens), len(self.tokens[0].vector)
        return tuple(round(sum(t.vector[i] for t in self.tokens) / n, 4) for i in range(dim))


def index(texts: dict[str, str], vocab: Vocab | None = None) -> tuple[list[Chunk], Vocab]:
    vocab = vocab or Vocab()
    return [Chunk(src, tuple(vocab.get(w) for w in words(t))) for src, t in texts.items()], vocab


# ------------------------------------------------------------------ before: every occurrence owns everything

class OwnToken:
    """What the first version did: a token object per occurrence, each with its own list for a vector."""

    def __init__(self, text: str, dim: int = DIM) -> None:
        self.text = text
        self.vector = list(vector_for(text, dim))


def naive_index(texts: dict[str, str]) -> list[tuple[str, list[OwnToken]]]:
    return [(src, [OwnToken(w) for w in words(t)]) for src, t in texts.items()]


class SharedButMutable:
    """The half-way house that bites: shared objects, but with a list someone can change."""

    def __init__(self) -> None:
        self._by_text: dict[str, OwnToken] = {}

    def get(self, text: str) -> OwnToken:
        return self._by_text.setdefault(text, OwnToken(text))


def normalise_in_place(tokens: list[OwnToken]) -> None:
    """One document's clean-up step: scale each vector to unit length, in place."""
    for t in tokens:
        size = sum(v * v for v in t.vector) ** 0.5
        t.vector[:] = [v / size for v in t.vector]


# ------------------------------------------------------------------ a corpus, and measuring it

SUBJECTS = ["your refund", "the order", "a cracked toy", "delivery in india", "the tracking link", "pla filament",
            "a return label", "the replacement part", "the shadow puzzle", "a gift card"]
VERBS = ["arrives within", "is sent after", "is checked within", "can take up to", "is refunded within", "ships in"]
TAILS = ["five working days", "two days of the return", "a week", "48 hours", "three to seven days", "one working day"]


def corpus(n: int = 2000) -> dict[str, str]:
    """n support snippets built from a few dozen words, like a real help centre (which repeats itself a lot)."""
    out = {}
    for i in range(n):
        s, v, t = SUBJECTS[i % len(SUBJECTS)], VERBS[(i // 3) % len(VERBS)], TAILS[(i // 7) % len(TAILS)]
        out[f"faq#{i}"] = f"{s} {v} {t} if the order number {1000 + i % 50} is on the form and the box is sealed"
    return out


def measure(build) -> tuple[object, int]:
    """Peak memory, in bytes, while `build()` runs and its result is kept."""
    tracemalloc.start()
    try:
        result = build()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak
