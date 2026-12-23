"""The textbook (GoF) version: a printed toy and the finishes you stack on it.

The four roles from the book:

    Component           Toy: what every toy can do (describe itself, say what it costs)
    ConcreteComponent   PrintedBlock: the thing being decorated
    Decorator           Finish: is a Toy, *has* a Toy, and passes calls through to it
    ConcreteDecorator   Sanded, Painted, Magnetic: each adds one thing on the way through

A Magnetic(Painted(Sanded(block))) is still a Toy, so anything that takes a Toy takes it.
Nobody had to write a MagneticPaintedSandedBlock class.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Toy(ABC):
    """The component interface. Decorators and the real thing both promise this."""

    @abstractmethod
    def describe(self) -> str: ...

    @abstractmethod
    def cost(self) -> float:
        """In rupees."""


class PrintedBlock(Toy):
    """The concrete component: a block straight off the printer."""

    def __init__(self, grams: float, rupees_per_gram: float = 2.0) -> None:
        self.grams, self.rupees_per_gram = grams, rupees_per_gram

    def describe(self) -> str:
        return f"printed block ({self.grams:g} g)"

    def cost(self) -> float:
        return self.grams * self.rupees_per_gram


class Finish(Toy):
    """The decorator base: holds a Toy and forwards everything to it, unchanged."""

    def __init__(self, toy: Toy) -> None:
        self._toy = toy

    def describe(self) -> str:
        return self._toy.describe()

    def cost(self) -> float:
        return self._toy.cost()


class Sanded(Finish):
    def describe(self) -> str:
        return f"{self._toy.describe()}, sanded smooth"

    def cost(self) -> float:
        return self._toy.cost() + 10


class Painted(Finish):
    def __init__(self, toy: Toy, colours: int = 2) -> None:
        super().__init__(toy)
        self.colours = colours

    def describe(self) -> str:
        return f"{self._toy.describe()}, painted in {self.colours} colour{'' if self.colours == 1 else 's'}"

    def cost(self) -> float:
        return self._toy.cost() + 15 * self.colours


class Magnetic(Finish):
    def __init__(self, toy: Toy, magnets: int = 2) -> None:
        super().__init__(toy)
        self.magnets = magnets

    def describe(self) -> str:
        return f"{self._toy.describe()}, with {self.magnets} magnet{'' if self.magnets == 1 else 's'}"

    def cost(self) -> float:
        return self._toy.cost() + 8 * self.magnets


def price_tag(toy: Toy) -> str:
    """Client code. It only knows about Toy, so it can't tell a bare block from a decorated one."""
    return f"{toy.describe()}: ₹{toy.cost():g}"


if __name__ == "__main__":
    block = PrintedBlock(grams=12)
    print(price_tag(block))
    print(price_tag(Magnetic(Painted(Sanded(block), colours=3))))
    print(price_tag(Painted(Painted(block, colours=1), colours=1)))  # two coats: the same decorator twice is fine
