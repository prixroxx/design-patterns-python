"""Design pattern series, part 6: Chain of Responsibility.

Input guardrails for a support bot, as a chain of small handlers: each one can pass a message
on (changed or not), or stop it there with a decision. Read the files in this order:

    classic.py      the textbook (GoF) version: a four-year-old's question passed along until someone can answer it
    before.py       the guard function we start from: every check in one function, in one order
    turns.py        what travels down the chain (Turn) and what comes back (Decision)
    checks.py       the plain functions the guards use: finding PII, scoring prompt injection
    guards.py       Guard (the handler base) and LengthLimit, PIIScrub, InjectionCheck, TopicPolicy, Audit
    chain.py        linking guards, building a chain from config, and the list-runner alternative
    assistant.py    the app: input chain, then the model, then an output chain
    demo.py         an end-to-end run, including what happens when a guard breaks
"""
