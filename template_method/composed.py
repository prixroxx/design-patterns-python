"""When Strategy beats Template Method: the scoring as objects you pass in, not methods you override.

The three evals in evals.py each pair one prompt with one way of scoring. That stops being true the
day someone asks "what does the QA set look like if a judge model marks it, not exact match?" With
inheritance, every new pairing of a task and a scorer is a new subclass, and two scorers at once is a
subclass that calls both. With composition, it's an argument.

    Scorer          the strategy interface: (answer, case) -> Score
    exact, key_points, fields
                    plain functions that are scorers
    Judge           a scorer that is itself a model call, with its own rubric and its own fixed settings
    ScoredEval      one EvalHarness subclass that takes its prompt, parser and scorers as arguments.
                    The skeleton is still the template method; only the variable steps moved out.
    evaluate        the same thing as one function call, for a notebook
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, Protocol

from .evals import JsonExtraction, normalise
from .harness import SEED, EvalHarness, Model, Report, Score
from .models import Case


class Scorer(Protocol):
    def __call__(self, answer: Any, case: Case) -> Score: ...


def exact(answer: str, case: Case) -> Score:
    accepted = case.expected if isinstance(case.expected, tuple) else (case.expected,)
    ok = normalise(answer) in {normalise(a) for a in accepted}
    return Score(1.0 if ok else 0.0, "matches" if ok else f"got {answer!r}")


def key_points(answer: str, case: Case) -> Score:
    low = answer.lower()
    kept = sum(any(w.lower() in low for w in point) for point in case.expected)
    return Score(kept / len(case.expected), f"{kept}/{len(case.expected)} key points")


def fields(answer: dict, case: Case) -> Score:
    keys = tuple(case.expected)
    right = sum(answer.get(k) == case.expected[k] for k in keys)
    return Score(right / len(keys), f"{right}/{len(keys)} fields")


JUDGE_SYSTEM = "You mark answers from a support bot. Reply with one digit from 1 to 5 and nothing else."


class Judge:
    """A scorer that asks another model. It has state (a model, a rubric), so it's an object, not a function.

    It calls its model at temperature 0 with the same fixed seed, because the harness's rule about
    settings only covers the calls the harness makes itself. A judge is a call the harness can't see.
    """

    def __init__(self, model: Model, rubric: str = "Is the answer correct and helpful for the question?") -> None:
        self.model = model
        self.rubric = rubric

    def __call__(self, answer: str, case: Case) -> Score:
        prompt = (f"{self.rubric}\n\nQuestion: {case.input}\nReference answer: {case.expected}\n"
                  f"Answer to mark: {answer}\n\nMark (1 to 5):")
        reply = self.model.complete(prompt, system=JUDGE_SYSTEM, temperature=0.0, seed=SEED)
        m = re.search(r"[1-5]", reply)
        if not m:
            return Score(0.0, f"judge gave no mark ({reply!r})")
        mark = int(m.group(0))
        return Score((mark - 1) / 4, f"{mark}/5")


class ScoredEval(EvalHarness):
    """Template Method for the skeleton, Strategy for the steps that vary.

    `scorers` is a dict of name -> scorer. The first one decides pass or fail; every one of them
    shows up in the report as its own metric.
    """

    def __init__(self, name: str, render: Callable[[Case], str], scorers: Mapping[str, Scorer], *,
                 parse: Callable[[str], Any] = str.strip, threshold: float = 1.0) -> None:
        if not scorers:
            raise ValueError("ScoredEval needs at least one scorer")
        self.name = name
        self._render = render
        self._parse = parse
        self.scorers = dict(scorers)
        self.threshold = threshold

    def render(self, case: Case) -> str:
        return self._render(case)

    def parse(self, raw: str) -> Any:
        return self._parse(raw)

    def score(self, answer: Any, case: Case) -> Score:
        scores = {name: scorer(answer, case) for name, scorer in self.scorers.items()}
        first = next(iter(scores.values()))
        why = "; ".join(f"{n}: {s.why}" for n, s in scores.items())
        return Score(first.value, why, {f"score:{n}": s.value for n, s in scores.items()})


def evaluate(model: Model, cases: Iterable[Case], *, render: Callable[[Case], str], scorers: Mapping[str, Scorer],
             parse: Callable[[str], Any] = str.strip, threshold: float = 1.0, name: str = "eval") -> Report:
    """One call, no class to write. It's still the template method underneath."""
    return ScoredEval(name, render, scorers, parse=parse, threshold=threshold).run(model, cases)


def qa_prompt(case: Case) -> str:
    return f"Question: {case.input}\nAnswer with just the answer, no explanation."


def order_prompt(case: Case) -> str:
    return JsonExtraction().render(case)


def order_parse(raw: str) -> dict:
    return JsonExtraction().parse(raw)
