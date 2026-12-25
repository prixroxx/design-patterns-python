"""The textbook version: the 3D printer in our spare room.

A printer does different things with the same button depending on what it's doing. Press "start" when
it's idle and it heats up; press it while it's printing and nothing happens; the filament runs out and
it pauses, but only if it was printing. The GoF answer is to give each of those situations its own
object, and let the printer hand every event to whichever one is current.

    Printer         the context: it holds the current state and forwards every event to it
    PrinterState    the state interface: one method per event, each ignoring the event by default
    Idle, Heating,  concrete states: each overrides only the events it cares about, and says
    Printing,       which state comes next by calling printer.go(...)
    Paused, Finished

Run it:  python -m state.classic
"""
from __future__ import annotations


class PrinterState:
    """The state interface. Every event is ignored unless a state says otherwise."""

    name = "?"

    def press_start(self, printer: "Printer") -> None:
        printer.ignored("press_start")

    def hot_enough(self, printer: "Printer") -> None:
        printer.ignored("hot_enough")

    def filament_out(self, printer: "Printer") -> None:
        printer.ignored("filament_out")

    def press_resume(self, printer: "Printer") -> None:
        printer.ignored("press_resume")

    def layer_done(self, printer: "Printer") -> None:
        printer.ignored("layer_done")

    def press_cancel(self, printer: "Printer") -> None:
        printer.ignored("press_cancel")


class Idle(PrinterState):
    name = "idle"

    def press_start(self, printer):
        printer.say("heating the bed to 60 and the nozzle to 220")
        printer.go(Heating())


class Heating(PrinterState):
    name = "heating"

    def hot_enough(self, printer):
        printer.say("hot enough: first layer")
        printer.go(Printing())

    def press_cancel(self, printer):
        printer.say("cancelled before the first layer, cooling down")
        printer.go(Idle())


class Printing(PrinterState):
    name = "printing"

    def layer_done(self, printer):
        printer.layer += 1
        if printer.layer == printer.layers:
            printer.say(f"layer {printer.layer} of {printer.layers}: done, plate cooling")
            printer.go(Finished())
        else:
            printer.say(f"layer {printer.layer} of {printer.layers}")

    def filament_out(self, printer):
        printer.say(f"out of filament at layer {printer.layer}: parking the head")
        printer.go(Paused())

    def press_cancel(self, printer):
        printer.say(f"cancelled at layer {printer.layer}: one more thing for the failed-prints box")
        printer.go(Idle())


class Paused(PrinterState):
    name = "paused"

    def press_resume(self, printer):
        printer.say(f"new spool in, back to layer {printer.layer + 1}")
        printer.go(Printing())

    def press_cancel(self, printer):
        printer.say("cancelled while paused")
        printer.go(Idle())


class Finished(PrinterState):
    name = "finished"

    def press_start(self, printer):
        printer.say("take the print off the plate first")


class Printer:
    """The context. It knows nothing about what each event means; the current state does."""

    def __init__(self, layers: int = 3) -> None:
        self.layers = layers
        self.layer = 0
        self.state: PrinterState = Idle()
        self.log: list[str] = []

    # the events: every one is forwarded to the current state
    def press_start(self):
        self.state.press_start(self)

    def hot_enough(self):
        self.state.hot_enough(self)

    def filament_out(self):
        self.state.filament_out(self)

    def press_resume(self):
        self.state.press_resume(self)

    def layer_done(self):
        self.state.layer_done(self)

    def press_cancel(self):
        self.state.press_cancel(self)

    # what the states use
    def go(self, state: PrinterState) -> None:
        self.log.append(f"  {self.state.name} -> {state.name}")
        self.state = state

    def say(self, text: str) -> None:
        self.log.append(f"[{self.state.name}] {text}")

    def ignored(self, event: str) -> None:
        self.log.append(f"[{self.state.name}] {event}: ignored")


def print_day() -> list[str]:
    """A Saturday's print: a press too many, a spool that runs out, and a resume."""
    p = Printer(layers=3)
    p.press_start()
    p.press_start()      # pressed twice, by someone small
    p.hot_enough()
    p.layer_done()
    p.filament_out()
    p.layer_done()       # can't finish a layer while paused
    p.press_resume()
    p.layer_done()
    p.layer_done()
    p.press_start()
    return p.log


if __name__ == "__main__":
    print("\n".join(print_day()))
