"""Where we start: three helper functions, each picking its own part from the environment.

In the codebase this comes from, they lived in three modules (llm.py, embeddings.py,
vectorstore.py), written by three people over a year. Each one is reasonable on its own. Read
together, they disagree about which environment you're in. The tests in test_factory.py pin
down two bugs that fall out of that:

1. Set APP_ENV=staging and nothing else, and you get the hosted model and the hosted index, but
   the *local* embedder, because get_embedder reads a different variable with a different
   default. Nothing fails at startup. The first question fails, in a request handler.
2. Mistype the environment (APP_ENV=prdo) and the else branches hand you production: the
   production model, the production index, on production's key.

(Do not copy this file.)
"""
from __future__ import annotations

import os
from typing import Mapping

from .parts import EchoModel, FakeCloud, HashEmbedder, HostedChat, HostedEmbedder, HostedIndex, InMemoryStore, LocalModel, Space
from .rag import answer, ingest

CLOUD = FakeCloud()  # the "real" cloud, shared by everything in this module


# ---- llm.py
def get_llm(environ: Mapping[str, str] | None = None, cloud: FakeCloud = CLOUD):
    env = (environ if environ is not None else os.environ).get("APP_ENV", "dev")
    if env == "test":
        return EchoModel()
    elif env == "dev":
        return LocalModel()
    else:  # staging, prod (and anything else)
        e = environ if environ is not None else os.environ
        model = "hosted-small" if env == "staging" else "hosted-large"
        return HostedChat(cloud, e.get("LLM_API_KEY"), model)


# ---- embeddings.py
def get_embedder(environ: Mapping[str, str] | None = None, cloud: FakeCloud = CLOUD):
    e = environ if environ is not None else os.environ
    env = e.get("ENV", "dev")  # this team called it ENV
    if env in ("dev", "test"):
        return HashEmbedder(Space("local-hash", 384))
    return HostedEmbedder(cloud, e.get("LLM_API_KEY"), e.get("EMBED_MODEL", "embed-v1"))


# ---- vectorstore.py
def get_store(environ: Mapping[str, str] | None = None, cloud: FakeCloud = CLOUD):
    e = environ if environ is not None else os.environ
    env = e.get("APP_ENV", "prod")  # "safer to default to the real index"
    if env == "test":
        return InMemoryStore(Space("local-hash", 384), "test")
    if env == "dev":
        return InMemoryStore(Space("local-hash", 384), "local")
    name = "docs-staging" if env == "staging" else "docs"
    return HostedIndex.open(cloud, e.get("LLM_API_KEY"), name, Space("embed-v1", 1024))


# ---- app.py
class Assistant:
    def __init__(self, environ: Mapping[str, str] | None = None, cloud: FakeCloud = CLOUD) -> None:
        self.model = get_llm(environ, cloud)
        self.embedder = get_embedder(environ, cloud)
        self.store = get_store(environ, cloud)

    def ingest(self, docs):
        return ingest(self.embedder, self.store, docs)

    def answer(self, question: str):
        return answer(self.model, self.embedder, self.store, question)
