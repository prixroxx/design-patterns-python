"""The textbook Builder, at home: one set of steps for a printed toy, two very different results.

My son wanted a toy elephant on wheels. It's printed in six parts, and there are two things I
need from the same design: a print plate for the printer (which parts, how many grams of
filament, how long) and an assembly card for a four-year-old (what to click into what, in order).

The Gang of Four's roles:

    ToyBuilder          the builder interface: one method per step
    PrintPlate          a concrete builder: turns the steps into a print plate
    AssemblyCard        another concrete builder: turns the same steps into instructions
    elephant(), camel() directors: the order of the steps for one toy, written once
    Plate, list[str]    the products, which have nothing in common

    python -m builder.classic
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class ToyBuilder(Protocol):
    def base(self, wheels: int) -> None: ...
    def body(self, colour: str) -> None: ...
    def legs(self, n: int) -> None: ...
    def head(self, trunk: bool) -> None: ...
    def ears(self) -> None: ...
    def saddle(self, pattern: str) -> None: ...


# ---------------------------------------------------------------- directors: the order, once

def elephant(b: ToyBuilder) -> None:
    """Wheels before the body (the body clips onto the axle block), head before the ears (the
    ears peg into the head), saddle last (it hides the join)."""
    b.base(wheels=4)
    b.body("orange")
    b.legs(4)
    b.head(trunk=True)
    b.ears()
    b.saddle("mirror-work")


def camel(b: ToyBuilder) -> None:
    """Same parts kit, a different toy: no ears step, a sand body, a tasselled saddle."""
    b.base(wheels=4)
    b.body("sand")
    b.legs(4)
    b.head(trunk=False)
    b.saddle("tassels")


# ---------------------------------------------------------------- builder 1: the print plate

@dataclass(frozen=True)
class Plate:
    parts: tuple[str, ...]
    grams: int
    minutes: int

    def __str__(self) -> str:
        return f"{len(self.parts)} parts, {self.grams} g, {self.minutes // 60} h {self.minutes % 60:02d} min: {', '.join(self.parts)}"


@dataclass
class PrintPlate:
    """Knows what each step costs in filament and time. Knows nothing about elephants."""

    parts: list[str] = field(default_factory=list)
    grams: int = 0
    minutes: int = 0

    def _add(self, part: str, grams: int, minutes: int) -> None:
        self.parts.append(part)
        self.grams += grams
        self.minutes += minutes

    def base(self, wheels: int) -> None:
        self._add(f"axle block + {wheels} wheels", 6 + 2 * wheels, 22 + 6 * wheels)

    def body(self, colour: str) -> None:
        self._add(f"body ({colour})", 24, 95)

    def legs(self, n: int) -> None:
        self._add(f"{n} legs", 3 * n, 9 * n)

    def head(self, trunk: bool) -> None:
        self._add("head with trunk" if trunk else "head", 11 if trunk else 8, 48 if trunk else 35)

    def ears(self) -> None:
        self._add("2 ears", 4, 18)

    def saddle(self, pattern: str) -> None:
        self._add(f"saddle cloth ({pattern})", 5, 26)

    def result(self) -> Plate:
        return Plate(tuple(self.parts), self.grams, self.minutes)


# ---------------------------------------------------------------- builder 2: the card for a small person

@dataclass
class AssemblyCard:
    """Knows how to say each step to a four-year-old. Knows nothing about grams."""

    steps: list[str] = field(default_factory=list)

    def _say(self, s: str) -> None:
        self.steps.append(f"{len(self.steps) + 1}. {s}")

    def base(self, wheels: int) -> None:
        self._say(f"Push the {wheels} wheels onto the axles. They should spin.")

    def body(self, colour: str) -> None:
        self._say(f"Click the {colour} body onto the wheel block. Listen for the click.")

    def legs(self, n: int) -> None:
        self._say(f"Put the {n} legs in their holes, two on each side.")

    def head(self, trunk: bool) -> None:
        self._say("Twist the head on. The trunk points down." if trunk else "Twist the head on.")

    def ears(self) -> None:
        self._say("Peg the ears on each side of the head.")

    def saddle(self, pattern: str) -> None:
        self._say(f"Lay the {pattern} saddle over the join. Done!")

    def result(self) -> list[str]:
        return list(self.steps)


def make(director, builder):
    """Run one director with one builder and return what that builder makes."""
    director(builder)
    return builder.result()


if __name__ == "__main__":
    print("elephant, plate:", make(elephant, PrintPlate()))
    print("camel, plate:   ", make(camel, PrintPlate()))
    print("elephant, card:")
    for line in make(elephant, AssemblyCard()):
        print("   ", line)
