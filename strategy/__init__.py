"""Strategy pattern, worked example: swappable chunking strategies for a RAG ingestion pipeline.

Read the files in this order:
    before.py     the if/elif version we start from
    chunking.py   the strategy interface and four concrete strategies
    pipeline.py   the context (Ingestor) that uses whichever strategy it is given
    registry.py   picking a strategy from config or from the document type
    demo.py       an end-to-end run that compares strategies on one question
"""
from .chunking import (
    ChunkingStrategy,
    FixedSizeChunker,
    MarkdownHeadingChunker,
    SentenceChunker,
    Span,
    strategy,
)
from .pipeline import Chunk, Document, Ingestor
from .registry import build_strategy, pick_strategy

__all__ = [
    "Chunk",
    "ChunkingStrategy",
    "Document",
    "FixedSizeChunker",
    "Ingestor",
    "MarkdownHeadingChunker",
    "SentenceChunker",
    "Span",
    "build_strategy",
    "pick_strategy",
    "strategy",
]
