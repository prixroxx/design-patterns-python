"""Choosing a strategy. Someone has to, and it shouldn't be the Ingestor.

Two common ways:
  * from configuration (a YAML file, an experiment flag, a request parameter), and
  * from the input itself (markdown gets the heading chunker, a transcript gets windows).
The if/elif ladder we deleted from the algorithm comes back here, once, as a lookup table.
"""
from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Callable, Mapping

from .chunking import ChunkingStrategy, FixedSizeChunker, MarkdownHeadingChunker, SentenceChunker, paragraphs
from .pipeline import Document

# name -> factory. Adding a strategy is one new class and one new line here.
STRATEGIES: dict[str, Callable[..., ChunkingStrategy]] = {
    "fixed": FixedSizeChunker,
    "sentence": SentenceChunker,
    "markdown": MarkdownHeadingChunker,
    "paragraph": lambda: paragraphs,
}


def build_strategy(config: Mapping[str, Any]) -> ChunkingStrategy:
    """`{"strategy": "fixed", "size": 400, "overlap": 40}` -> FixedSizeChunker(400, 40)."""
    options = dict(config)
    name = options.pop("strategy", None)
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)}")
    if name == "markdown" and isinstance(options.get("inner"), Mapping):
        options["inner"] = build_strategy(options["inner"])  # strategies all the way down
    return STRATEGIES[name](**options)


BY_EXTENSION: dict[str, Callable[[], ChunkingStrategy]] = {
    ".md": lambda: MarkdownHeadingChunker(800),
    ".txt": lambda: SentenceChunker(500),
    ".log": lambda: FixedSizeChunker(1000, 100),
}


def pick_strategy(doc: Document) -> ChunkingStrategy:
    """Pick by file type, with fixed windows as the safe default."""
    factory = BY_EXTENSION.get(PurePosixPath(doc.source).suffix.lower())
    return factory() if factory else FixedSizeChunker(500, 50)
