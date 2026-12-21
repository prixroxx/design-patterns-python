"""The context: the class that *uses* a strategy without knowing which one it has.

`Ingestor` does the work every chunking approach shares: tidy the text, ask the
strategy where to cut, check the answer, and turn spans into labelled `Chunk`s ready
for an embedding model and a vector store. Swap the strategy and none of this changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .chunking import ChunkingStrategy, Span


@dataclass(frozen=True)
class Document:
    source: str  # a path or URL; the extension is used to pick a strategy in registry.py
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    start: int
    end: int
    text: str
    strategy: str
    meta: Mapping[str, str] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.source}#{self.index}"


def normalise(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\t", "    ").strip()


class Ingestor:
    """Turns documents into chunks using whichever strategy it was given."""

    def __init__(self, strategy: ChunkingStrategy, *, min_chars: int = 1) -> None:
        self.strategy = strategy
        self.min_chars = min_chars

    @property
    def strategy(self) -> ChunkingStrategy:
        return self._strategy

    @strategy.setter
    def strategy(self, value: ChunkingStrategy) -> None:
        # Swappable at run time. The check is structural: any object with `name` and `split`.
        if not isinstance(value, ChunkingStrategy):
            raise TypeError(f"{value!r} is not a ChunkingStrategy (needs .name and .split)")
        self._strategy = value

    def ingest(self, doc: Document) -> list[Chunk]:
        text = normalise(doc.text)
        spans = self._strategy.split(text)
        self._check(spans, len(text))
        chunks = []
        for span in spans:
            raw = text[span.start : span.end]
            piece = raw.strip()
            if len(piece) < self.min_chars:
                continue
            lead = len(raw) - len(raw.lstrip())
            start = span.start + lead
            chunks.append(
                Chunk(
                    source=doc.source,
                    index=len(chunks),
                    start=start,
                    end=start + len(piece),
                    text=piece,
                    strategy=self._strategy.name,
                    meta=dict(span.meta),
                )
            )
        return chunks

    def _check(self, spans: list[Span], n: int) -> None:
        """Defend the contract. A buggy strategy fails loudly here, not silently in search results."""
        last = -1
        for sp in spans:
            if not (0 <= sp.start < sp.end <= n):
                raise ValueError(f"{self._strategy.name} returned {sp} outside 0..{n}")
            if sp.start < last:
                raise ValueError(f"{self._strategy.name} returned spans out of order at {sp}")
            last = sp.start
