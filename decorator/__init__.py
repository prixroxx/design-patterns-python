"""Design pattern series, part 3: Decorator.

One LLM client, wrapped in retries, caching and tracing, without changing a line of it.
Read the files in this order:

    classic.py      the textbook (GoF) version: a printed toy and the finishes you stack on it
    before.py       the client we start from: retries, caching and tracing all inside one method
    llm.py          the component: Request, Response, the LLMClient protocol and a FakeLLM
    decorators.py   ClientDecorator, Retrying, Caching, Tracing (and the Tracer they report to)
    stack.py        building a stack from config, and looking inside one
    functional.py   Python's @decorator syntax: the same idea applied to functions, and how it differs
    demo.py         an end-to-end run, including what happens when you change the order
"""
