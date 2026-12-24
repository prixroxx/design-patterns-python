"""Where we start: three eval scripts, each copied from the one before and then changed a little.

They were written months apart by three people (one of them me). Each has its own loop, its own
prompt wrapper and its own idea of what a score is. Three bugs, found by the tests in
tests/test_template_method.py:

  1. eval_qa skips a case when the model call fails (`continue`), so a timeout disappears from the
     denominator and the score goes *up*.
  2. eval_summary kept the production settings it was copied from: temperature 0.7 and no seed. Its
     score moves between runs with nobody changing anything.
  3. eval_json appends to a module-level RESULTS list and never empties it, so the second run in
     the same process reports both runs together.

None of the three is wrong in an interesting way. They're wrong in the way copies drift.
"""
from __future__ import annotations

import json
import re

from .evals import normalise
from .harness import SYSTEM

RESULTS: list[float] = []  # bug 3: lives as long as the process does


def eval_qa(model, cases):
    scores = []
    for case in cases:
        prompt = f"Question: {case.input}\nAnswer with just the answer, no explanation."
        try:
            out = model.complete(prompt, system=SYSTEM, temperature=0.0, seed=1234)
        except Exception:
            continue  # bug 1: a failed call should be a failed case, not a missing one
        accepted = case.expected if isinstance(case.expected, tuple) else (case.expected,)
        scores.append(1.0 if normalise(out) in {normalise(a) for a in accepted} else 0.0)
    return sum(scores) / len(scores)


def eval_summary(model, cases):
    total = 0.0
    for case in cases:
        prompt = f"Summarise this customer message in one sentence for the support team.\n\nMessage: {case.input}"
        out = model.complete(prompt, system=SYSTEM, temperature=0.7)  # bug 2: copied from the bot's config
        low = out.lower()
        kept = [any(w.lower() in low for w in point) for point in case.expected]
        words = len(out.split())
        brevity = 1.0 if words <= 25 else max(0.0, 1 - (words - 25) / 25)
        total += sum(kept) / len(kept) * brevity
    return total / len(cases)


def eval_json(model, cases):
    for case in cases:
        prompt = ("Extract the order from this message as JSON with the keys order_id, item and quantity "
                  f"(a number). Reply with the JSON only.\n\nMessage: {case.input}")
        out = model.complete(prompt, system=SYSTEM, temperature=0.0, seed=1234)
        m = re.search(r"\{.*\}", out, re.S)
        try:
            data = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            data = {}
        keys = ("order_id", "item", "quantity")
        RESULTS.append(sum(data.get(k) == case.expected[k] for k in keys) / len(keys))
    return sum(RESULTS) / len(RESULTS), len(RESULTS)  # bug 3: mean and count over every run so far
