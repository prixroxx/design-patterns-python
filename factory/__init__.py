"""Design pattern series, part 5: Factory Method and Abstract Factory.

One RAG assistant, and the matched sets of parts (chat model, embedder, vector store, reranker)
it runs on in tests, on a laptop, in staging and in production. Read the files in this order:

    classic.py      the textbook (GoF) versions: a toy workshop, and themed learning kits
    before.py       where we start: three helpers that each pick a part from the environment
    parts.py        the products: four interfaces, fakes of each, and a FakeCloud
    rag.py          the code that uses the parts: ingest, answer, and the Assistant
    app.py          Factory Method: RagApp leaves "which class?" to its subclasses
    settings.py     configuration, read once (and a classmethod factory, Settings.from_env)
    stacks.py       Abstract Factory: StackFactory, four families, a registry, and the match check
    pythonic.py     the same ideas with functions, and registering with __init_subclass__
    demo.py         an end-to-end run, including the three ways before.py goes wrong
"""
