"""The textbook version: a coding robot for a kid, and a second-hand kit that speaks another language.

The GoF example adapts a text view to a drawing editor's Shape interface. Mine is from the kitchen
table: my son's turtle-style programs say "forward 20 cm, turn 90 degrees", and the robot kit we
were given counts wheel steps and quarter turns. The adapter lets the old programs drive the new
robot without either of them changing.
"""
from __future__ import annotations

from typing import Protocol


class Robot(Protocol):
    """The target: what the kid's programs expect a robot to do."""

    def forward(self, cm: float) -> None: ...
    def turn(self, degrees: float) -> None: ...


def square(robot: Robot, side_cm: float = 20) -> None:
    """The client: a program written for any Robot. It knows nothing about kits."""
    for _ in range(4):
        robot.forward(side_cm)
        robot.turn(90)


class TurtleBot:
    """A robot that already speaks the target interface."""

    def __init__(self) -> None:
        self.log: list[str] = []

    def forward(self, cm: float) -> None:
        self.log.append(f"forward {cm:g} cm")

    def turn(self, degrees: float) -> None:
        self.log.append(f"turn {degrees:g}°")


class StepKit:
    """The adaptee: a useful robot with an interface nobody here asked for.

    It drives in wheel steps (2.5 cm each) and only turns in quarter turns, left or right.
    """

    STEP_CM = 2.5

    def __init__(self) -> None:
        self.log: list[str] = []

    def drive(self, steps: int) -> None:
        self.log.append(f"drive {steps} steps")

    def rotate(self, direction: str, quarter_turns: int) -> None:
        if direction not in ("L", "R"):
            raise ValueError("direction is 'L' or 'R'")
        self.log.append(f"rotate {direction} x{quarter_turns}")


def to_steps(cm: float) -> int:
    return round(cm / StepKit.STEP_CM)


def to_quarter_turns(degrees: float) -> tuple[str, int]:
    """Degrees, turtle style (positive is left), to the kit's (direction, quarter turns)."""
    if degrees % 90:
        raise ValueError(f"this robot turns in quarter turns; {degrees:g}° isn't one")
    quarters = int(degrees // 90)
    return ("L" if quarters > 0 else "R"), abs(quarters)


class StepKitAdapter:
    """An object adapter: holds a StepKit, and offers the Robot interface on top of it.

    Two kinds of translation, the same two every adapter has: units (cm to steps, degrees to
    quarter turns) and conventions (positive degrees turn left, like a turtle). And one honest
    refusal: the kit can't turn 45 degrees, so the adapter says so rather than rounding.
    """

    def __init__(self, kit: StepKit) -> None:
        self.kit = kit

    def forward(self, cm: float) -> None:
        self.kit.drive(to_steps(cm))

    def turn(self, degrees: float) -> None:
        self.kit.rotate(*to_quarter_turns(degrees))


class StepKitRobot(StepKit):
    """A class adapter: *is* a StepKit, and adds the Robot methods by inheriting.

    Shorter, and it keeps every StepKit method available. It also ties the adapter to this one
    class: it can't adapt a StepKit someone else already built, or a subclass of it.
    """

    def forward(self, cm: float) -> None:
        self.drive(to_steps(cm))

    def turn(self, degrees: float) -> None:
        self.rotate(*to_quarter_turns(degrees))


if __name__ == "__main__":
    for robot, log in ((t := TurtleBot(), t), (StepKitAdapter(k := StepKit()), k), (r := StepKitRobot(), r)):
        square(robot)
        print(f"{type(robot).__name__:<15} {', '.join(log.log[:2])}, ... ({len(log.log)} moves)")
