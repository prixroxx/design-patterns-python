"""The code that uses the products: put documents in, ask a question, get an answer with sources.

`Assistant` is the client of the Abstract Factory. It's given a Stack (a matched set of parts)
and never asks where the parts came from, which environment it's in, or what any of them cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .parts import ChatModel, Embedder, Hit, KeepOrder, Reranker, VectorStore

DOCS = {
    "pla": "PLA prints well with the nozzle at 200 to 220 C and the bed at 60 C.",
    "petg": "PETG wants a hotter nozzle, 230 to 250 C, and a bed around 80 C.",
    "plate": "Wipe the build plate with isopropyl alcohol so the first layer sticks.",
    "tpu": "TPU is flexible, so print it slowly, around 20 to 30 mm per second.",
    "clog": "If the nozzle clogs, heat it up and push filament through by hand.",
}


def build_prompt(question: str, hits: Sequence[Hit], style: str = "plain") -> str:
    rule = "Answer in one short sentence." if style == "concise" else "Answer from the context."
    context = "\n".join(f"- {h.text}" for h in hits)
    return f"{rule}\nContext:\n{context}\nQuestion: {question}"


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...]


def ingest(embedder: Embedder, store: VectorStore, docs: Mapping[str, str]) -> int:
    ids, texts = list(docs), list(docs.values())
    store.add(ids, embedder.embed(texts), texts)
    return len(ids)


def answer(model: ChatModel, embedder: Embedder, store: VectorStore, question: str,
           k: int = 2, reranker: Reranker | None = None, style: str = "plain") -> Answer:
    (vector,) = embedder.embed([question])
    hits = store.search(vector, k=k + 2)  # fetch a few spare for the reranker
    hits = (reranker or KeepOrder()).rerank(question, hits)[:k]
    return Answer(model.generate(build_prompt(question, hits, style)), tuple(h.id for h in hits))


class Assistant:
    """Uses whatever Stack it's given. Doesn't import a single concrete part."""

    def __init__(self, stack, k: int = 2, style: str = "plain") -> None:
        self.stack, self.k, self.style = stack, k, style

    def ingest(self, docs: Mapping[str, str]) -> int:
        return ingest(self.stack.embedder, self.stack.store, docs)

    def answer(self, question: str) -> Answer:
        s = self.stack
        return answer(s.model, s.embedder, s.store, question, self.k, s.reranker, self.style)
