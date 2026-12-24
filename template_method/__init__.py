"""Design pattern series, part 8: Template Method.

An evaluation harness for an LLM support bot: the steps of an eval run are fixed in one base class,
and each kind of eval fills in only the steps that differ. Read the files in this order:

    classic.py      the textbook (GoF) version: a science morning that always goes in the same order
    before.py       three copy-pasted eval scripts that have drifted apart, with three bugs
    models.py       a test case (Case) and a scripted model (FakeModel) that records every call
    harness.py      EvalHarness: the template method `run`, the steps it calls, and what comes back
    evals.py        ExactMatchQA, JsonExtraction and SummaryCoverage: three evals, three small subclasses
    composed.py     the same skeleton with the scoring passed in as strategies, and when that's better
    demo.py         an end-to-end run, then the old scripts on the same data, then the composed version
"""
