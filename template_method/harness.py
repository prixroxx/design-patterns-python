"""The abstract class: EvalHarness, whose `run` is the template method.

    SYSTEM, SEED    what every eval call uses, fixed here so no eval can drift from production
    Score           what a scorer returns: a value from 0 to 1, why, and optional named parts
    Unparseable     what `parse` raises when the reply can't be read; the case fails, it isn't an error
    CaseResult      one case, after the steps: prompt, raw reply, answer, score, passed, error
    Report          a whole run: the results and the metrics
    EvalHarness     the template. `run` and `run_case` are the fixed skeleton and can't be overridden.
                    Subclasses fill in two primitive operations, `render` and `score`, and may change
                    the hooks: `parse`, `passes`, `aggregate`, `before_run`, `on_result`, `after_run`.

The skeleton is where the rules that make a number trustworthy live: every case counts, a failed
call counts as a failed case (score 0) and never disappears, the model runs at temperature 0 with a
fixed seed and the production system prompt, and each run starts with nothing left over from the last.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, final

from .models import Case

SYSTEM = "You are the support assistant for Layer by Layer, a shop that sells 3D printed toys. Answer briefly."
SEED = 1234


class Model(Protocol):
    def complete(self, prompt: str, *, system: str = "", temperature: float = 0.0, seed: int | None = None) -> str: ...


@dataclass(frozen=True)
class Score:
    value: float
    why: str = ""
    parts: Mapping[str, float] = field(default_factory=dict)


class Unparseable(ValueError):
    """The reply came back, but it isn't in a shape we can score (JSON cut off half way, say)."""


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    prompt: str
    raw: str | None
    answer: Any
    score: float
    passed: bool
    why: str = ""
    error: str | None = None
    parts: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Report:
    name: str
    results: tuple[CaseResult, ...]
    metrics: Mapping[str, float]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def errors(self) -> int:
        return sum(r.error is not None for r in self.results)

    def summary(self) -> str:
        m = ", ".join(f"{k} {v:.2f}" for k, v in self.metrics.items())
        return f"{self.name}: {self.passed}/{self.total} passed, {self.errors} errors ({m})"


class EvalHarness(ABC):
    """The abstract class. Subclass it, fill in `render` and `score`, and leave `run` alone."""

    name = "eval"
    threshold = 1.0  # a hook as an attribute: the score a case needs to pass

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # typing.final only warns a type checker. This stops the class being made at all.
        super().__init_subclass__(**kwargs)
        for method in ("run", "run_case"):
            if method in cls.__dict__:
                raise TypeError(f"{cls.__name__} overrides {method}(); change a step or a hook instead")

    # ------------------------------------------------------------ the template method

    @final
    def run(self, model: Model, cases: Iterable[Case]) -> Report:
        cases = list(cases)
        ids = [c.id for c in cases]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.name}: case ids must be unique")
        self.before_run(cases)
        results = tuple(self.run_case(model, case) for case in cases)
        report = Report(self.name, results, dict(self.aggregate(results)))
        self.after_run(report)
        return report

    @final
    def run_case(self, model: Model, case: Case) -> CaseResult:
        prompt = self.render(case)
        try:
            raw = model.complete(prompt, system=SYSTEM, temperature=0.0, seed=SEED)
        except Exception as e:  # a failed call is a failed case: score 0, and it still counts
            result = CaseResult(case.id, prompt, None, None, 0.0, False, error=f"{type(e).__name__}: {e}")
            self.on_result(result)
            return result
        try:
            answer = self.parse(raw)
        except Unparseable as e:
            result = CaseResult(case.id, prompt, raw, None, 0.0, False, why=f"unparseable: {e}")
            self.on_result(result)
            return result
        s = self.score(answer, case)
        if not 0.0 <= s.value <= 1.0:
            raise ValueError(f"{type(self).__name__}.score gave {s.value} for {case.id}; scores run from 0 to 1")
        result = CaseResult(case.id, prompt, raw, answer, s.value, self.passes(s.value, case), s.why, parts=s.parts)
        self.on_result(result)
        return result

    # ------------------------------------------------------------ primitive operations: fill these in

    @abstractmethod
    def render(self, case: Case) -> str:
        """The prompt for one case."""

    @abstractmethod
    def score(self, answer: Any, case: Case) -> Score:
        """How good the answer is, from 0 to 1, and why."""

    # ------------------------------------------------------------ hooks: change these if you need to

    def parse(self, raw: str) -> Any:
        """Turn the raw reply into the thing `score` compares. Raise Unparseable if you can't."""
        return raw.strip()

    def passes(self, score: float, case: Case) -> bool:
        return score >= self.threshold

    def aggregate(self, results: tuple[CaseResult, ...]) -> Mapping[str, float]:
        n = len(results) or 1
        metrics = {"mean": sum(r.score for r in results) / n,
                   "pass_rate": sum(r.passed for r in results) / n}
        for name in sorted({k for r in results for k in r.parts}):
            metrics[name] = sum(r.parts.get(name, 0.0) for r in results) / n
        return metrics

    def before_run(self, cases: list[Case]) -> None:
        """Called once, before the first case. Empty on purpose."""

    def on_result(self, result: CaseResult) -> None:
        """Called after every case, errors and unparseable replies included. Empty on purpose."""

    def after_run(self, report: Report) -> None:
        """Called once, with the finished report. Empty on purpose."""
