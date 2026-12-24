"""The textbook (GoF) versions, with toys instead of mazes and window toolkits.

Factory Method: a workshop knows how to make a toy (make the piece, finish it, box it) but leaves
*which kind of piece* to its subclasses. A printing workshop prints; a wood workshop carves.

Abstract Factory: a learning kit is a board, counters and cards that go together. A SpaceKit
makes a space set, an OceanKit an ocean set. Whoever packs the box asks one kit factory for every
piece, so a box never ends up with a planet board and fish counters.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


# ================================================================ Factory Method

@dataclass
class Piece:
    material: str
    shape: str
    hours: float

    def finish(self) -> str:
        return f"{self.shape} in {self.material}"


class PrintedPiece(Piece):
    def finish(self) -> str:
        return f"{self.shape} printed in {self.material}, supports snapped off"


class CarvedPiece(Piece):
    def finish(self) -> str:
        return f"{self.shape} carved from {self.material}, sanded and oiled"


class Workshop(ABC):
    """The creator. make_toy is the real work; make_piece is the factory method."""

    @abstractmethod
    def make_piece(self, shape: str) -> Piece: ...

    def make_toy(self, shape: str) -> str:
        piece = self.make_piece(shape)  # which class? not this method's business
        return f"boxed: {piece.finish()} ({piece.hours:g} h)"


class PrinterWorkshop(Workshop):
    def make_piece(self, shape: str) -> Piece:
        return PrintedPiece("PLA", shape, hours=2.5)


class WoodWorkshop(Workshop):
    def make_piece(self, shape: str) -> Piece:
        return CarvedPiece("neem wood", shape, hours=6)


# ================================================================ Abstract Factory

@dataclass(frozen=True)
class KitPart:
    theme: str
    kind: str
    look: str


class KitFactory(ABC):
    """One method per kind of part. One subclass per theme."""

    theme: str

    @abstractmethod
    def make_board(self) -> KitPart: ...

    @abstractmethod
    def make_counters(self) -> KitPart: ...

    @abstractmethod
    def make_cards(self) -> KitPart: ...


class SpaceKit(KitFactory):
    theme = "space"

    def make_board(self) -> KitPart:
        return KitPart("space", "board", "the solar system, planets to scale-ish")

    def make_counters(self) -> KitPart:
        return KitPart("space", "counters", "eight rockets")

    def make_cards(self) -> KitPart:
        return KitPart("space", "cards", "'how far is it?' cards")


class OceanKit(KitFactory):
    theme = "ocean"

    def make_board(self) -> KitPart:
        return KitPart("ocean", "board", "a reef, sunlit zone to the trench")

    def make_counters(self) -> KitPart:
        return KitPart("ocean", "counters", "eight fish")

    def make_cards(self) -> KitPart:
        return KitPart("ocean", "cards", "'how deep is it?' cards")


def pack_box(kit: KitFactory) -> list[KitPart]:
    """The client: knows there's a board, counters and cards. Doesn't know which theme."""
    return [kit.make_board(), kit.make_counters(), kit.make_cards()]


def themes(box: list[KitPart]) -> set[str]:
    return {p.theme for p in box}
