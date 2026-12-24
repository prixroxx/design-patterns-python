"""The textbook (GoF) version: a rangoli on a dot grid, with undo, redo and a flower macro.

The roles from the book:

    Command          Command: execute() and undo()
    ConcreteCommand  PlaceDot, FillRow, and Macro (a command made of commands)
    Receiver         Grid: the thing that actually changes
    Invoker          Pad: the buttons. It runs commands and keeps the history, and knows nothing about grids
    Client           whoever builds the commands and hands them to the pad (here, the functions at the bottom)

The Pad never learns what a dot is. It holds objects that know how to do something and how to take it
back, and that's enough for it to offer undo and redo for any command anyone writes later.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

EMPTY = "."


class Grid:
    """The receiver. A rangoli is drawn on a grid of dots; each dot is empty or has a colour."""

    def __init__(self, rows: int = 5, cols: int = 5) -> None:
        self.rows, self.cols = rows, cols
        self.cells: dict[tuple[int, int], str] = {}

    def get(self, r: int, c: int) -> str:
        return self.cells.get((r, c), EMPTY)

    def set(self, r: int, c: int, colour: str) -> None:
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise IndexError(f"({r}, {c}) is off the grid")
        if colour == EMPTY:
            self.cells.pop((r, c), None)
        else:
            self.cells[(r, c)] = colour

    def render(self) -> str:
        return "\n".join(" ".join(self.get(r, c)[0] for c in range(self.cols)) for r in range(self.rows))


class Command(ABC):
    @abstractmethod
    def execute(self) -> None: ...

    @abstractmethod
    def undo(self) -> None: ...


class PlaceDot(Command):
    """Puts one colour on one dot. Remembers what was there, so undo can put it back."""

    def __init__(self, grid: Grid, r: int, c: int, colour: str) -> None:
        self.grid, self.r, self.c, self.colour = grid, r, c, colour
        self.before: str | None = None

    def execute(self) -> None:
        self.before = self.grid.get(self.r, self.c)
        self.grid.set(self.r, self.c, self.colour)

    def undo(self) -> None:
        self.grid.set(self.r, self.c, self.before)


class FillRow(Command):
    def __init__(self, grid: Grid, r: int, colour: str) -> None:
        self.grid, self.r, self.colour = grid, r, colour
        self.before: list[str] = []

    def execute(self) -> None:
        self.before = [self.grid.get(self.r, c) for c in range(self.grid.cols)]
        for c in range(self.grid.cols):
            self.grid.set(self.r, c, self.colour)

    def undo(self) -> None:
        for c, colour in enumerate(self.before):
            self.grid.set(self.r, c, colour)


class Macro(Command):
    """A command made of commands. Undo takes them back newest first, which is the only order that works."""

    def __init__(self, *commands: Command) -> None:
        self.commands = list(commands)

    def execute(self) -> None:
        for cmd in self.commands:
            cmd.execute()

    def undo(self) -> None:
        for cmd in reversed(self.commands):
            cmd.undo()


class Pad:
    """The invoker: the buttons, and the two stacks behind Undo and Redo."""

    def __init__(self) -> None:
        self.done: list[Command] = []
        self.undone: list[Command] = []

    def press(self, cmd: Command) -> None:
        cmd.execute()
        self.done.append(cmd)
        self.undone.clear()  # a new drawing step makes the old "redo" meaningless

    def undo(self) -> bool:
        if not self.done:
            return False
        cmd = self.done.pop()
        cmd.undo()
        self.undone.append(cmd)
        return True

    def redo(self) -> bool:
        if not self.undone:
            return False
        cmd = self.undone.pop()
        cmd.execute()
        self.done.append(cmd)
        return True


def flower(grid: Grid, r: int, c: int, petal: str = "orange", centre: str = "teal") -> Macro:
    """Client code: a flower is five dots, and one press of a button."""
    return Macro(PlaceDot(grid, r, c, centre), PlaceDot(grid, r - 1, c, petal), PlaceDot(grid, r + 1, c, petal),
                 PlaceDot(grid, r, c - 1, petal), PlaceDot(grid, r, c + 1, petal))


def session() -> list[str]:
    """What a four-year-old does with a drawing pad: a flower, a border, a regret, a change of heart."""
    grid, pad, shots = Grid(), Pad(), []
    pad.press(flower(grid, 2, 2))
    shots.append(grid.render())
    pad.press(FillRow(grid, 0, "sand"))
    shots.append(grid.render())
    pad.undo()  # no, not the border
    shots.append(grid.render())
    pad.redo()  # yes, the border
    shots.append(grid.render())
    return shots


if __name__ == "__main__":
    for label, shot in zip(["flower", "border", "undo", "redo"], session()):
        print(f"{label}:\n{shot}\n")
