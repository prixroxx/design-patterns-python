"""The textbook (GoF) version: a 3D printing project as a tree of parts and assemblies.

The roles from the book:

    Component   Printable: anything that can say how much filament and time it takes
    Leaf        Part: one printed piece
    Composite   Assembly: a group of printables, which is a printable itself
    Client      whoever asks for a total: it never checks whether it has a part or an assembly

An assembly answers by asking its children and adding up. A child can be a part or another assembly;
the assembly doesn't care, and neither does the client. That's the whole pattern: a part and a group
of parts answer the same questions, so code that asks them doesn't need to know which it's holding.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Printable(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def grams(self) -> float: ...

    @abstractmethod
    def minutes(self) -> int: ...

    def parts(self) -> int:
        return 1

    def bill(self, indent: str = "") -> list[str]:
        return [f"{indent}{self.name}: {self.grams():g} g, {self.minutes()} min"]


class Part(Printable):
    """A leaf. It knows its own numbers, because the slicer told us."""

    def __init__(self, name: str, grams: float, minutes: int) -> None:
        super().__init__(name)
        self._grams, self._minutes = grams, minutes

    def grams(self) -> float:
        return self._grams

    def minutes(self) -> int:
        return self._minutes


class Assembly(Printable):
    """A composite. It has no numbers of its own: it asks its children, whatever they are."""

    def __init__(self, name: str, *children: Printable) -> None:
        super().__init__(name)
        self.children: list[Printable] = list(children)

    def add(self, child: Printable) -> Assembly:
        self.children.append(child)
        return self

    def grams(self) -> float:
        return round(sum(c.grams() for c in self.children), 1)

    def minutes(self) -> int:
        return sum(c.minutes() for c in self.children)

    def parts(self) -> int:
        return sum(c.parts() for c in self.children)

    def bill(self, indent: str = "") -> list[str]:
        lines = super().bill(indent)
        for c in self.children:
            lines += c.bill(indent + "  ")
        return lines


def shadow_puzzle_kit() -> Assembly:
    """A made-up kit with made-up numbers, shaped like the shadow puzzle from the blog."""
    pieces = Assembly("shadow pieces", Part("star", 9, 38), Part("rocket", 12, 51), Part("cat", 10, 44))
    lamp = Assembly("lamp stand", Part("stand base", 31, 96), Part("lamp arm", 8, 35))
    return Assembly("shadow puzzle kit", Part("base plate", 64, 182), pieces, lamp)


def summary(thing: Printable) -> str:
    """Client code. One part or the whole kit: same three questions."""
    return f"{thing.name}: {thing.parts()} part(s), {thing.grams():g} g, {thing.minutes() // 60} h {thing.minutes() % 60} min"
