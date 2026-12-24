"""The textbook versions first, both from our house.

Facade: the print button. A 3D print is five subsystems that have to be asked in the right order
(slice, heat the bed, heat the nozzle, level, load filament, print). My son presses one button.

Proxy: Dad's remote. It has the same buttons as the TV's remote, so my son can't tell them apart.
But it only switches the TV on when the first video is asked for, and after three videos it says
no. The TV never knows.
"""
from __future__ import annotations

from typing import Protocol


# ---------------------------------------------------------------- Facade

class Slicer:
    def slice(self, model: str, layer_mm: float) -> str:
        return model.rsplit(".", 1)[0] + f"-{layer_mm}mm.gcode"


class Bed:
    def __init__(self) -> None:
        self.temp = 20

    def heat(self, temp: int) -> str:
        self.temp = temp
        return f"bed at {temp} C"

    def level(self) -> str:
        if self.temp < 50:
            raise RuntimeError("level a cold bed and the first layer won't stick")
        return "bed levelled"


class Hotend:
    def __init__(self) -> None:
        self.temp = 20

    def heat(self, temp: int) -> str:
        self.temp = temp
        return f"nozzle at {temp} C"


class Spool:
    def load(self, hotend: Hotend, material: str) -> str:
        if hotend.temp < 180:
            raise RuntimeError("filament won't feed into a cold nozzle")
        return f"{material} loaded"


class Printer:
    def run(self, gcode: str) -> str:
        return f"printing {gcode}"


class PrintButton:
    """The facade. It knows the order and the temperatures; the person pressing it doesn't have to."""

    TEMPS = {"PLA": (220, 60), "PETG": (250, 75)}  # nozzle, bed

    def __init__(self, slicer=None, bed=None, hotend=None, spool=None, printer=None) -> None:
        self.slicer, self.bed, self.hotend = slicer or Slicer(), bed or Bed(), hotend or Hotend()
        self.spool, self.printer = spool or Spool(), printer or Printer()

    def press(self, model: str, material: str = "PLA") -> list[str]:
        nozzle, bed = self.TEMPS[material]
        gcode = self.slicer.slice(model, 0.2)
        return [
            f"sliced {gcode}",
            self.bed.heat(bed),
            self.hotend.heat(nozzle),
            self.bed.level(),
            self.spool.load(self.hotend, material),
            self.printer.run(gcode),
        ]


def by_hand(model: str) -> list[str]:
    """What the button saves you from: the same steps, in an order that looks fine and isn't."""
    bed, hotend = Bed(), Hotend()
    steps = [f"sliced {Slicer().slice(model, 0.2)}", bed.level()]  # raises: the bed is still cold
    return steps + [bed.heat(60), hotend.heat(220), Spool().load(hotend, "PLA")]


# ---------------------------------------------------------------- Proxy

class Remote(Protocol):
    def play(self, video: str) -> str: ...


class TV:
    """The real subject. Switching it on is slow, and it will play videos all day if you let it."""

    switched_on = 0  # how many TVs have been switched on, across the house

    def __init__(self) -> None:
        TV.switched_on += 1
        self.played: list[str] = []

    def play(self, video: str) -> str:
        self.played.append(video)
        return f"playing {video}"


class DadRemote:
    """The proxy. Same `play`, so it fits in a small hand that expects a remote."""

    def __init__(self, limit: int = 3) -> None:
        self.limit = limit
        self._tv: TV | None = None
        self.asked = 0

    def play(self, video: str) -> str:
        self.asked += 1
        if self.asked > self.limit:
            return "that's enough screens for today, let's build something"
        if self._tv is None:
            self._tv = TV()  # lazy: nobody switches the TV on until someone asks for a video
        return self._tv.play(video)


def evening(remote: Remote, videos: list[str]) -> list[str]:
    """Client code. It holds a Remote and has no idea which kind."""
    return [remote.play(v) for v in videos]


def main() -> None:
    for step in PrintButton().press("shadow-puzzle.3mf"):
        print(f"button:  {step}")
    try:
        by_hand("shadow-puzzle.3mf")
    except RuntimeError as e:
        print(f"by hand: {e}")
    for line in evening(DadRemote(limit=3), ["The End of the Universe", "Elements", "Lightning", "one more?"]):
        print(f"remote:  {line}")
    print(f"TVs switched on: {TV.switched_on}")


if __name__ == "__main__":
    main()
