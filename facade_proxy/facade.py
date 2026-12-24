"""The facade: one call for "answer this customer's question from their own documents".

RagService knows which parts to call, in which order, with which settings, and what the safe
defaults are. Callers get `ask(question, tenant=...)` and an Answer. The parts are still there,
public, for the admin tool and the eval harness that need to reach past it: a facade simplifies,
it doesn't lock anyone out.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .parts import Chunk, Doc, Embedder, Hit, KeywordReranker, MemoryStore, Model, PromptBuilder, chunk, cited
from .provider import FakeClock

DONT_KNOW = "I don't know. I've passed your question to a person."


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...]  # the chunk refs the answer cites, like "returns#1"
    tenant: str
    model_called: bool
    seconds: float  # on the service's clock, from question to answer


class RagService:
    """The facade over embedder, store, reranker, prompt builder and model."""

    def __init__(self, embedder: Embedder, store: MemoryStore, reranker: KeywordReranker,
                 prompts: PromptBuilder, model: Model, *, clock: FakeClock | None = None,
                 k: int = 4, min_score: float = 0.1) -> None:
        self.embedder, self.store, self.reranker, self.prompts, self.model = embedder, store, reranker, prompts, model
        self.clock = clock or FakeClock()
        self.k, self.min_score = k, min_score

    def add(self, docs: Iterable[Doc]) -> int:
        """Chunk, embed and store documents. Returns how many chunks went in."""
        chunks: list[Chunk] = [c for d in docs for c in chunk(d)]
        self.store.add(chunks, [self.embedder.embed(c.text) for c in chunks])
        return len(chunks)

    def retrieve(self, question: str, *, tenant: str) -> list[Hit]:
        """One level down: the sources `ask` would use, without calling the model. Still tenant-safe."""
        if not tenant:
            raise ValueError("tenant is required: a search without one reads every customer's documents")
        hits = self.store.search(self.embedder.embed(question), k=self.k, where={"tenant": tenant})
        hits = [h for h in hits if h.score >= self.min_score]
        return self.reranker.rerank(question, hits)

    def ask(self, question: str, *, tenant: str) -> Answer:
        """The one call. Retrieve inside the tenant, skip the model when nothing relevant was
        found, build the prompt one way, and return the answer with the sources it cites."""
        start = self.clock.now()
        hits = self.retrieve(question, tenant=tenant)
        if not hits:
            return Answer(DONT_KNOW, (), tenant, False, self.clock.now() - start)
        text = self.model.complete(self.prompts.build(question, hits))
        return Answer(text, cited(text, hits), tenant, True, self.clock.now() - start)


def build(model: Model, *, clock: FakeClock | None = None, docs: Iterable[Doc] = (), **settings) -> RagService:
    """The one place the parts are chosen. Settings that callers may change are keyword arguments;
    everything else is decided here, once."""
    service = RagService(settings.pop("embedder", None) or _default_embedder(), MemoryStore(),
                         KeywordReranker(keep=settings.pop("keep", 2)), PromptBuilder(), model,
                         clock=clock, **settings)
    service.add(docs)
    return service


def _default_embedder() -> Embedder:
    from .parts import HashEmbedder
    return HashEmbedder()
