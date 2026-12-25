"""The textbook version first, from our house: one 3D printer, so one print queue.

Everyone in the house who wants something printed adds it to the queue: me, for a hinge, and a
four-year-old, for another shadow puzzle. If each of us had our own queue, two jobs would
start on one printer. So the queue is a Singleton: one instance, and one place to get it.

Here it is four ways, the four shapes you'll find in the wild, each with its quirks:

    PrintQueue         __new__ returns the one instance (and the __init__ trap that goes with it)
    SingletonMeta      a metaclass that remembers one instance per class
    singleton          a class decorator that swaps the class for a function
    Spoolroom          Borg, or Monostate: many instances that share one __dict__
"""
from __future__ import annotations

import threading
from typing import Any, Callable


# ---------------------------------------------------------------- 1. __new__

class NaivePrintQueue:
    """The version everyone writes first. __new__ hands back the one instance, but Python still
    calls __init__ on whatever __new__ returns, every time. So every `NaivePrintQueue()` empties it."""

    _instance: NaivePrintQueue | None = None

    def __new__(cls) -> NaivePrintQueue:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        self.jobs: list[str] = []  # runs on every call: the queue is emptied each time someone asks for it

    def add(self, job: str) -> int:
        self.jobs.append(job)
        return len(self.jobs)


class PrintQueue:
    """The textbook Singleton, done carefully: one instance, made once, under a lock, with its
    state set up in __new__ (so it only happens the first time) and no __init__ to re-run."""

    _instance: PrintQueue | None = None
    _lock = threading.Lock()

    def __new__(cls) -> PrintQueue:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:  # checked again: another thread may have made it while we waited
                    inst = super().__new__(cls)
                    inst.jobs = []
                    cls._instance = inst
        return cls._instance

    def add(self, job: str) -> int:
        self.jobs.append(job)
        return len(self.jobs)

    def next(self) -> str | None:
        return self.jobs.pop(0) if self.jobs else None

    @classmethod
    def _reset_for_tests(cls) -> None:
        """Every singleton grows one of these, sooner or later. It's the first sign of trouble."""
        cls._instance = None


# ---------------------------------------------------------------- 2. metaclass

class SingletonMeta(type):
    """Any class made with this metaclass has one instance per class. Calling the class a second
    time returns the first instance, and the arguments of the second call are ignored."""

    _instances: dict[type, Any] = {}
    _lock = threading.RLock()  # re-entrant: a singleton whose __init__ asks for another one mustn't deadlock

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls not in SingletonMeta._instances:
            with SingletonMeta._lock:
                if cls not in SingletonMeta._instances:
                    SingletonMeta._instances[cls] = super().__call__(*args, **kwargs)
        return SingletonMeta._instances[cls]

    @staticmethod
    def _reset_for_tests() -> None:
        SingletonMeta._instances.clear()


class Printer(metaclass=SingletonMeta):
    """The printer in the corner. `Printer(nozzle=0.6)` after `Printer()` is still the 0.4 one."""

    def __init__(self, nozzle: float = 0.4) -> None:
        self.nozzle = nozzle


# ---------------------------------------------------------------- 3. class decorator

def singleton(cls: type) -> Callable[..., Any]:
    """Replace the class with a function that always returns the same instance. Short, popular,
    and it quietly takes the class away: the name now refers to a function, so isinstance() and
    subclassing stop working."""
    instances: dict[type, Any] = {}

    def get(*args: Any, **kwargs: Any) -> Any:
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    get.__wrapped__ = cls  # type: ignore[attr-defined]
    get.cache_clear = instances.clear  # type: ignore[attr-defined]
    return get


@singleton
class FilamentShelf:
    """The one shelf of spools. After @singleton, `FilamentShelf` is a function, not a class."""

    def __init__(self) -> None:
        self.spools = {"PLA orange": 1.0, "PLA teal": 0.4}


# ---------------------------------------------------------------- 4. Borg (Monostate)

class Borg:
    """Alex Martelli's alternative: let there be many instances, but give them all one __dict__.
    `a is b` is False, and it doesn't matter, because what you can see is shared."""

    _shared: dict[str, Any] = {}

    def __init__(self) -> None:
        self.__dict__ = self._shared


class Spoolroom(Borg):
    """Where the printed toys wait to be collected. Every Spoolroom() sees the same shelf."""

    def __init__(self) -> None:
        super().__init__()
        self.__dict__.setdefault("waiting", [])

    def put(self, toy: str) -> None:
        self.waiting.append(toy)

    @staticmethod
    def _reset_for_tests() -> None:
        Borg._shared.clear()


def reset_all() -> None:
    """For tests and the demo: put every classic singleton back as it was before anyone asked."""
    NaivePrintQueue._instance = None
    PrintQueue._reset_for_tests()
    SingletonMeta._reset_for_tests()
    FilamentShelf.cache_clear()
    Spoolroom._reset_for_tests()


def main() -> str:
    reset_all()
    out = []
    me, son = PrintQueue(), PrintQueue()
    me.add("hinge for the gate")
    son.add("shadow puzzle, again")
    out.append(f"__new__:    one queue? {me is son}. jobs: {me.jobs}")

    a = NaivePrintQueue()
    a.add("hinge for the gate")
    NaivePrintQueue()  # someone else asks for the queue
    out.append(f"naive:      after a second NaivePrintQueue(), jobs: {a.jobs}")

    p = Printer()
    q = Printer(nozzle=0.6)
    out.append(f"metaclass:  Printer(nozzle=0.6) is the first one: {p is q}, nozzle {q.nozzle}")

    shelf = FilamentShelf()
    try:
        isinstance(shelf, FilamentShelf)
        out.append("decorator:  isinstance works")
    except TypeError as e:
        out.append(f"decorator:  same shelf: {shelf is FilamentShelf()}, but isinstance(shelf, FilamentShelf) -> TypeError: {e}")

    x, y = Spoolroom(), Spoolroom()
    x.put("dinosaur")
    out.append(f"Borg:       x is y: {x is y}, but y.waiting = {y.waiting}")
    reset_all()
    return "\n".join(out)


if __name__ == "__main__":
    print(main())
