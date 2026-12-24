"""Design pattern series, part 11: Facade and Proxy.

A support bot's retrieval-augmented answers behind one call (the facade), and its model behind a
stand-in that loads it on first use and keeps it under the provider's rate limit (the proxy).
Read the files in this order:

    classic.py      the textbook versions: a 3D printer's one print button, and Dad's TV remote
    before.py       the app we start from: every entry point wires up retrieval by hand
    parts.py        the subsystem: chunker, embedder, vector store, reranker, prompt builder
    provider.py     the far side: a fake clock, and a model that is slow to start and strict about rate
    facade.py       RagService: one `ask(question, tenant=...)` over all of the parts
    proxy.py        TokenBucket and ModelProxy: lazy loading and rate limiting behind the Model interface
    pythonic.py     the generic `__getattr__` proxy, its trap, and what the standard library already has
    demo.py         an end-to-end run, then the same burst through before.py
"""
