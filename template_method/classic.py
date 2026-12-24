"""The textbook version: a science morning at our kitchen table.

Every experiment goes in the same order, because that's the part that teaches: ask a question, make
a guess *before* touching anything, set up, watch, explain, tidy up. The experiments differ only in
the details. So the order lives in one method on the base class (the template method), and each
experiment fills in the steps.

    Experiment.run      the template method: the order, written once. Subclasses don't override it.
    question, setup,    primitive operations: abstract, every experiment must say these
    observe, explain
    prediction, tidy    hook operations: they have a default, and an experiment may change it
    adult_needed        a hook too, as a plain attribute: the base class checks it at the right moment

Run it:  python -m template_method.classic
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Experiment(ABC):
    """The abstract class."""

    adult_needed = False

    def run(self) -> list[str]:
        """The template method. The order is the lesson, so it lives here and nowhere else."""
        log = [f"Question: {self.question()}",
               f"Guess first: {self.prediction()}"]
        if self.adult_needed:
            log.append("Grown-up: goggles on, and stand back")
        log += [f"Set up: {step}" for step in self.setup()]
        log += [f"Watch: {self.observe()}",
                f"Why: {self.explain()}",
                f"Tidy up: {self.tidy()}"]
        return log

    # primitive operations: every experiment must fill these in
    @abstractmethod
    def question(self) -> str: ...

    @abstractmethod
    def setup(self) -> list[str]: ...

    @abstractmethod
    def observe(self) -> str: ...

    @abstractmethod
    def explain(self) -> str: ...

    # hooks: sensible defaults, change them if you like
    def prediction(self) -> str:
        return "no idea yet, which is a fine guess"

    def tidy(self) -> str:
        return "everything back in the box"


class FloatOrSink(Experiment):
    def question(self):
        return "Does an orange float? Does it float without its peel?"

    def prediction(self):
        return "both float, oranges are round"

    def setup(self):
        return ["fill the big bowl with water", "one orange as it is", "one orange, peeled"]

    def observe(self):
        return "the whole orange floats, the peeled one sinks"

    def explain(self):
        return "the peel is full of tiny air pockets, like a life jacket"


class VinegarVolcano(Experiment):
    adult_needed = True

    def question(self):
        return "What happens when vinegar meets baking soda?"

    def setup(self):
        return ["clay volcano on a tray", "two spoons of baking soda inside", "a little red food colouring"]

    def observe(self):
        return "foam pours out of the top and down the sides"

    def explain(self):
        return "an acid and a base make carbon dioxide gas, and the gas makes bubbles"

    def tidy(self):
        return "tray in the sink, and the floor, and the cat"


class ShadowClock(Experiment):
    def question(self):
        return "Can a stick tell the time?"

    def setup(self):
        return ["a stick in a pot of sand on the balcony", "a chalk mark at the shadow's tip every hour"]

    def observe(self):
        return "the shadow walks round the stick and is shortest at lunch"

    def explain(self):
        return "the Sun moves across the sky, so the shadow moves the other way"


def morning() -> list[Experiment]:
    return [FloatOrSink(), VinegarVolcano(), ShadowClock()]


if __name__ == "__main__":
    for exp in morning():
        print(type(exp).__name__)
        for line in exp.run():
            print("  " + line)
