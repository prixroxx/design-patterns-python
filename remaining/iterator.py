"""Iterator: walk through a collection one item at a time without knowing how it is stored.

Documents come from an API a page at a time; tokens come from a model one at a time. The code that
uses them wants a plain `for` loop. An iterator gives it one, fetches the next page only when the
loop gets there, and stops fetching the moment the loop stops.
"""
from __future__ import annotations

from contextlib import closing
from itertools import islice
from typing import Iterable, Iterator


class DocsAPI:
    """A paginated document API: `list(cursor)` returns one page and the cursor for the next (or None)."""

    def __init__(self, n: int = 11, page_size: int = 3) -> None:
        self.docs = [{"id": f"doc-{i}", "text": f"policy paragraph {i}"} for i in range(n)]
        self.page_size = page_size
        self.pages_fetched = 0

    def list(self, cursor: str | None = None) -> tuple[list[dict], str | None]:
        self.pages_fetched += 1
        start = int(cursor or 0)
        end = start + self.page_size
        return self.docs[start:end], (str(end) if end < len(self.docs) else None)


# ------------------------------------------------------------------ the book's shape: a class with __next__

class PageIterator:
    """The textbook iterator: it holds the position (cursor and a buffer) so the caller doesn't."""

    def __init__(self, api: DocsAPI) -> None:
        self.api = api
        self.cursor: str | None = None
        self.buffer: list[dict] = []
        self.finished = False

    def __iter__(self) -> "PageIterator":
        return self

    def __next__(self) -> dict:
        while not self.buffer:
            if self.finished:
                raise StopIteration
            self.buffer, self.cursor = self.api.list(self.cursor)
            self.finished = self.cursor is None
        return self.buffer.pop(0)


# ------------------------------------------------------------------ the Python way: a generator

def iter_docs(api: DocsAPI) -> Iterator[dict]:
    """The same iterator, as a generator. The position lives in the paused function."""
    cursor = None
    while True:
        page, cursor = api.list(cursor)
        yield from page
        if cursor is None:
            return


class Library:
    """An iterable, not an iterator: every `for` over it starts a fresh walk."""

    def __init__(self, api: DocsAPI) -> None:
        self.api = api

    def __iter__(self) -> Iterator[dict]:
        return iter_docs(self.api)


def batched(items: Iterable, n: int) -> Iterator[tuple]:
    """itertools.batched, for Python before 3.12."""
    it = iter(items)
    while batch := tuple(islice(it, n)):
        yield batch


def embed_all(docs: Iterable[dict], batch_size: int = 4) -> Iterator[tuple[str, int]]:
    """A lazy pipeline: docs in, (id, batch number) out, a batch at a time, never the whole list."""
    for n, batch in enumerate(batched(docs, batch_size), 1):
        for d in batch:
            yield d["id"], n


# ------------------------------------------------------------------ streaming tokens

class Stream:
    """A model's reply, token by token. The connection is open until the generator finishes or is closed."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.log: list[str] = []

    def tokens(self) -> Iterator[str]:
        self.log.append("connection opened")
        sent = 0
        try:
            for word in self.text.split():
                sent += 1
                yield word
        finally:
            self.log.append(f"connection closed after {sent} tokens")


def first_words(stream: Stream, n: int) -> list[str]:
    """Take n tokens and close the stream at once, even though we stopped early."""
    with closing(stream.tokens()) as tokens:
        return list(islice(tokens, n))


# ------------------------------------------------------------------ before: fetch it all, then loop

def all_docs(api: DocsAPI) -> list[dict]:
    out, cursor = [], None
    while True:
        page, cursor = api.list(cursor)
        out.extend(page)
        if cursor is None:
            return out
