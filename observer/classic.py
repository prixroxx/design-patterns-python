"""The Observer pattern as the Gang of Four drew it, before we make it Pythonic.

A Subject keeps a list of observers and calls `update(subject)` on each when its state
changes. Each observer then *pulls* whatever it needs from the subject. Here the subject
is a 3D print job, because my printer is the most observed object in the house.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Observer(ABC):
    @abstractmethod
    def update(self, subject: "Subject") -> None: ...


class Subject:
    def __init__(self) -> None:
        self._observers: list[Observer] = []

    def attach(self, observer: Observer) -> None:
        if observer not in self._observers:
            self._observers.append(observer)

    def detach(self, observer: Observer) -> None:
        self._observers.remove(observer)

    def notify(self) -> None:
        # Iterate over a copy: an observer may detach itself (or another) while we loop.
        for observer in list(self._observers):
            observer.update(self)


class PrintJob(Subject):
    """The concrete subject. It changes state and tells whoever is listening. That's all."""

    def __init__(self, name: str, layers: int) -> None:
        super().__init__()
        self.name, self.layers = name, layers
        self.layer, self.state = 0, "queued"

    @property
    def progress(self) -> float:
        return self.layer / self.layers

    def print_layer(self) -> None:
        self.state = "printing"
        self.layer += 1
        if self.layer == self.layers:
            self.state = "done"
        self.notify()

    def fail(self, reason: str) -> None:
        self.state = f"failed: {reason}"
        self.notify()


class ProgressBar(Observer):
    def __init__(self, width: int = 20) -> None:
        self.width, self.frames = width, []

    def update(self, job: PrintJob) -> None:  # pull: read what we need off the subject
        filled = round(job.progress * self.width)
        self.frames.append(f"[{'#' * filled}{'.' * (self.width - filled)}] {job.layer}/{job.layers}")


class PhoneAlert(Observer):
    """Only cares about the end. Detaches itself once it has spoken, which is why notify() copies the list."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def update(self, job: PrintJob) -> None:
        if job.state == "done" or job.state.startswith("failed"):
            self.sent.append(f"{job.name}: {job.state}")
            job.detach(self)


class FilamentCounter(Observer):
    def __init__(self, grams_per_layer: float) -> None:
        self.grams_per_layer, self.used = grams_per_layer, 0.0

    def update(self, job: PrintJob) -> None:
        self.used = round(job.layer * self.grams_per_layer, 2)
