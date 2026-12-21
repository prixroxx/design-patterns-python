"""The Strategy pattern's two halves that live here:

* `ChunkingStrategy`, the interface every strategy promises to honour, and
* the concrete strategies: fixed-size windows, sentence packing, markdown sections,
  and any plain function wrapped with the `@strategy` decorator.

A strategy's whole job is one decision: where to cut. It gets the text and returns
spans (start and end offsets). It doesn't strip, number, label, embed or store
anything. That's the context's job (see pipeline.py), and keeping the line there is
what makes the strategies small, swappable and easy to test.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class Span:
    """A half-open slice of the text, text[start:end], plus optional notes for the chunk."""

    start: int
    end: int
    meta: Mapping[str, str] = field(default_factory=dict)

    def shifted(self, offset: int) -> "Span":
        return Span(self.start + offset, self.end + offset, self.meta)


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Anything with a `name` and a `split(text) -> list[Span]` is a chunking strategy.

    The contract (pipeline.Ingestor checks it at run time, tests/ checks it for every strategy):
      * spans are inside the text: 0 <= start < end <= len(text)
      * spans are in order of their start offset
    Overlap is allowed, gaps are allowed (whitespace between sentences, for example).
    """

    name: str

    def split(self, text: str) -> list[Span]: ...


# --------------------------------------------------------------------------- fixed size


class FixedSizeChunker:
    """Windows of `size` characters, each overlapping the last by `overlap`.

    Dumb, fast and predictable. Good for logs, transcripts and anything without structure.
    """

    def __init__(self, size: int = 500, overlap: int = 50) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if not 0 <= overlap < size:
            raise ValueError("overlap must be at least 0 and smaller than size")
        self.size, self.overlap = size, overlap
        self.name = f"fixed({size}/{overlap})"

    def split(self, text: str) -> list[Span]:
        spans, start = [], 0
        while start < len(text):
            end = min(start + self.size, len(text))
            spans.append(Span(start, end))
            if end == len(text):
                break
            start = end - self.overlap
        return spans


# --------------------------------------------------------------------------- sentences

_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s|$)|$)", re.S)


class SentenceChunker:
    """Packs whole sentences into chunks of at most `max_chars`.

    A single sentence longer than `max_chars` is cut into fixed windows, so the size
    promise holds even for the one engineer who writes 900-character sentences.
    """

    def __init__(self, max_chars: int = 500) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars
        self.name = f"sentence({max_chars})"
        self._fallback = FixedSizeChunker(max_chars, 0)

    def _sentences(self, text: str) -> list[Span]:
        spans = []
        for m in _SENTENCE.finditer(text):
            s, e = m.start(), m.end()
            if e - s > self.max_chars:
                spans.extend(sp.shifted(s) for sp in self._fallback.split(text[s:e]))
            else:
                spans.append(Span(s, e))
        return spans

    def split(self, text: str) -> list[Span]:
        spans: list[Span] = []
        start = end = None
        for sent in self._sentences(text):
            if start is None:
                start, end = sent.start, sent.end
            elif sent.end - start <= self.max_chars:
                end = sent.end
            else:
                spans.append(Span(start, end))
                start, end = sent.start, sent.end
        if start is not None:
            spans.append(Span(start, end))
        return spans


# --------------------------------------------------------------------------- markdown

_HEADING = re.compile(r"^(#{1,6}) +(.+?)\s*$", re.M)


class MarkdownHeadingChunker:
    """One chunk per markdown section, labelled with its heading path ("Setup > Bed").

    A section longer than `max_chars` is handed to another strategy, `inner`. That's
    strategies composing: this one decides the coarse cut, the inner one the fine cut,
    and neither knows how the other works.
    """

    def __init__(self, max_chars: int = 800, inner: ChunkingStrategy | None = None) -> None:
        self.max_chars = max_chars
        self.inner = inner or SentenceChunker(max_chars)
        self.name = f"markdown({max_chars}, inner={self.inner.name})"

    def split(self, text: str) -> list[Span]:
        heads = list(_HEADING.finditer(text))
        bounds = [0] + [h.start() for h in heads if h.start() > 0] + [len(text)]
        trail: list[tuple[int, str]] = []  # (level, title) of the headings above us
        spans: list[Span] = []
        for s, e in zip(bounds, bounds[1:]):
            m = _HEADING.match(text, s)
            if m:
                level, title = len(m.group(1)), m.group(2)
                trail = [t for t in trail if t[0] < level] + [(level, title)]
            meta = {"section": " > ".join(t for _, t in trail)} if trail else {}
            if e - s <= self.max_chars:
                if text[s:e].strip():
                    spans.append(Span(s, e, meta))
            else:
                for sp in self.inner.split(text[s:e]):
                    spans.append(Span(sp.start + s, sp.end + s, {**sp.meta, **meta}))
        return spans


# --------------------------------------------------------------------------- functions


class _FunctionStrategy:
    def __init__(self, name: str, fn: Callable[[str], list[tuple[int, int]]]) -> None:
        self.name, self._fn = name, fn
        self.__doc__ = fn.__doc__

    def split(self, text: str) -> list[Span]:
        return [Span(s, e) for s, e in self._fn(text)]


def strategy(name: str) -> Callable[[Callable[[str], list[tuple[int, int]]]], ChunkingStrategy]:
    """Turn a plain function `text -> [(start, end), ...]` into a strategy.

    In Python a strategy doesn't need a class. A function is already an object you
    can pass around; this decorator only gives it a name and the Span return type.
    """

    def wrap(fn: Callable[[str], list[tuple[int, int]]]) -> ChunkingStrategy:
        return _FunctionStrategy(name, fn)

    return wrap


@strategy("paragraph")
def paragraphs(text: str) -> list[tuple[int, int]]:
    """One chunk per blank-line-separated paragraph."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\s*$)", text, re.S)]
