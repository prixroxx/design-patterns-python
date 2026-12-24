"""Where we start: a support app where every entry point does retrieval-augmented answering by hand.

The web chat was written first. The Slack bot was copied from it a month later, by someone in a
hurry. Both build their own limiter, because the provider sent a 429 once and everyone agreed
"we need rate limiting". The model client is made in __init__, because that's where clients go.

It works in the demo. It has three bugs, all found by tests that just pin down what it does
(see the end of tests/test_facade_proxy.py).
"""
from __future__ import annotations

from .parts import Doc, HashEmbedder, KeywordReranker, MemoryStore, PromptBuilder, chunk, cited
from .provider import HostedModel, Provider
from .proxy import TokenBucket


class SupportApp:
    def __init__(self, provider: Provider, docs: list[Doc]) -> None:
        self.provider = provider
        self.embedder = HashEmbedder()
        self.store = MemoryStore()
        chunks = [c for d in docs for c in chunk(d)]
        self.store.add(chunks, [self.embedder.embed(c.text) for c in chunks])
        self.model = HostedModel(provider)  # two seconds, on every start, whether or not anyone asks anything

    def ask_web(self, question: str, tenant: str) -> dict:
        limiter = TokenBucket(rate=2, burst=3, clock=self.provider.clock)  # a fresh, full bucket every call
        if limiter.try_take():
            return {"text": "busy, try again", "sources": []}
        hits = self.store.search(self.embedder.embed(question), k=4, where={"tenant": tenant})
        hits = [h for h in hits if h.score >= 0.1]
        hits = KeywordReranker(keep=2).rerank(question, hits)
        if not hits:
            return {"text": "I don't know. I've passed your question to a person.", "sources": []}
        text = self.model.complete(PromptBuilder().build(question, hits))
        return {"text": text, "sources": list(cited(text, hits))}

    def ask_slack(self, question: str, tenant: str) -> str:
        limiter = TokenBucket(rate=2, burst=3, clock=self.provider.clock)
        if limiter.try_take():
            return "busy, try again"
        hits = self.store.search(self.embedder.embed(question), k=4)  # copied before the tenant filter was added
        hits = KeywordReranker(keep=2).rerank(question, [h for h in hits if h.score >= 0.1])
        if not hits:
            return "I don't know."
        text = self.model.complete(PromptBuilder().build(question, hits))
        return f"{text} (sources: {', '.join(cited(text, hits))})"
