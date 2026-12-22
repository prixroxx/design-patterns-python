"""EventBus: the subject's notification machinery, pulled out so any object can use it.

What it adds to the textbook Subject, one decision at a time:
  * observers are plain callables: a function, a bound method or an object with __call__
  * subscribe() takes the event types you care about and returns a Subscription you can cancel
  * one observer raising doesn't stop the others, or the agent (errors="isolate", the default)
  * an observer may publish while being notified; that event waits its turn, so every
    observer sees events in the same order
  * subscribing or cancelling during delivery is safe
  * weak=True holds the observer by weak reference, so a forgotten subscription can't keep it alive
"""
from __future__ import annotations

import logging
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from .events import Event

log = logging.getLogger(__name__)


class Observer(Protocol):
    def __call__(self, event: Event) -> None: ...


@dataclass(frozen=True)
class ObserverError:
    observer: str
    event: Event
    error: Exception


class Subscription:
    """What subscribe() hands back. Cancel it to stop listening, or use it as a context manager."""

    def __init__(self, bus: "EventBus", target: Callable[[], Observer | None], types: tuple[type[Event], ...], label: str) -> None:
        self._bus, self._target, self.types, self.label = bus, target, types, label
        self.active = True

    def observer(self) -> Observer | None:
        return self._target()

    def cancel(self) -> None:
        if self.active:
            self.active = False
            self._bus._forget(self)

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, *exc: object) -> None:
        self.cancel()

    def __repr__(self) -> str:
        names = ", ".join(t.__name__ for t in self.types)
        return f"<Subscription {self.label} to {names}{'' if self.active else ' (cancelled)'}>"


def _label(fn: object) -> str:
    return getattr(fn, "__qualname__", None) or type(fn).__qualname__


class EventBus:
    def __init__(self, *, errors: Literal["isolate", "raise"] = "isolate") -> None:
        self._subs: list[Subscription] = []
        self._queue: deque[Event] = deque()
        self._delivering = False
        self._errors_mode = errors
        self.errors: list[ObserverError] = []

    # -- subscribing -------------------------------------------------------------------

    def subscribe(self, observer: Observer, *, to: type[Event] | tuple[type[Event], ...] = Event, weak: bool = False) -> Subscription:
        if not callable(observer):
            raise TypeError(f"{observer!r} is not callable; an observer is anything you can call with an event")
        types = to if isinstance(to, tuple) else (to,)
        if not all(isinstance(t, type) and issubclass(t, Event) for t in types):
            raise TypeError(f"`to` must be Event subclasses, got {to!r}")
        if weak:
            # A bound method needs WeakMethod: a plain ref to `obj.method` dies at once.
            ref = weakref.WeakMethod(observer) if hasattr(observer, "__self__") else weakref.ref(observer)
            target: Callable[[], Observer | None] = ref
        else:
            target = lambda: observer  # noqa: E731
        sub = Subscription(self, target, types, _label(observer))
        self._subs = [*self._subs, sub]  # replace, don't append: see _deliver
        return sub

    def _forget(self, sub: Subscription) -> None:
        # Rebuild rather than remove in place: delivery may be looping over the old list.
        self._subs = [s for s in self._subs if s is not sub]

    @property
    def subscriptions(self) -> list[Subscription]:
        return [s for s in self._subs if s.active]

    # -- publishing --------------------------------------------------------------------

    def publish(self, event: Event) -> None:
        self._queue.append(event)
        if self._delivering:
            return  # an observer published from inside delivery: it waits its turn
        self._delivering = True
        try:
            while self._queue:
                self._deliver(self._queue.popleft())
        finally:
            self._delivering = False
            self._queue.clear()  # only non-empty if "raise" mode stopped us part-way

    def _deliver(self, event: Event) -> None:
        for sub in self._subs:  # self._subs is replaced, never mutated, so this loop is safe
            if not sub.active or not isinstance(event, sub.types):
                continue
            observer = sub.observer()
            if observer is None:  # a weak observer was garbage-collected
                sub.cancel()
                continue
            try:
                observer(event)
            except Exception as exc:  # noqa: BLE001 - that's the point
                if self._errors_mode == "raise":
                    raise
                self.errors.append(ObserverError(sub.label, event, exc))
                log.warning("observer %s failed on %s: %r", sub.label, event.kind, exc)
