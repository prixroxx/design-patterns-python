"""Design pattern series, part 12: Builder.

Chat requests to a model provider, built one named step at a time and checked as a whole
before anything is sent; and the prompt inside them, built from sections to fit a token budget.
Read the files in this order:

    classic.py      the textbook version: one toy design, a print plate and a four-year-old's assembly card
    before.py       where we start: a request class whose constructor grew to fourteen arguments
    provider.py     the far side: a fake provider that checks payloads like a real one, and a client
    request.py      the product: ChatRequest, frozen all the way down, and its JSON
    builder.py      RequestBuilder: fluent steps that check their own argument, build() that checks the rest
    presets.py      the director's job: functions that hand back a configured, fresh builder
    prompt.py       PromptBuilder: sections in, a prompt that fits a token budget out
    pythonic.py     keyword-only frozen dataclasses and dataclasses.replace(), before you need a builder
    demo.py         an end-to-end run, then the same jobs through before.py
"""
