"""The same ideas with less class: what factories often look like in Python.

In Python, a class is already a factory (call it and you get an instance), and so is any function
that returns an object. So a lot of "factory" code needs no Factory class at all:

  * pass a callable: `defaultdict(list)`, `field(default_factory=dict)`, `Thread(target=...)`;
  * use a classmethod as an alternative constructor: `Settings.from_env`, `dict.fromkeys`;
  * keep a dict of functions instead of a hierarchy of factory classes (below).

And when you do want classes, `__init_subclass__` can register them without a decorator (below).
"""
from __future__ import annotations

from typing import Callable

from .parts import EchoModel, FakeCloud, HashEmbedder, InMemoryStore, KeepOrder, LocalModel, Space
from .settings import Settings
from .stacks import Stack, StackFactory, check_matched


# ---------------------------------------------------------------- a family as a function

def matched(family: str, model, embedder, make_store: Callable[[Space], object], reranker=None) -> Stack:
    """The one rule every family keeps, written once: the store is made for the embedder's space."""
    store = make_store(embedder.space)
    check_matched(embedder, store, family)
    return Stack(model, embedder, store, reranker or KeepOrder(), family)


def testing_family(settings: Settings, cloud: FakeCloud) -> Stack:
    return matched("test", EchoModel(), HashEmbedder(Space("test-hash", 64)), lambda s: InMemoryStore(s, "test"))


def dev_family(settings: Settings, cloud: FakeCloud) -> Stack:
    return matched("dev", LocalModel(), HashEmbedder(Space("local-hash", 384)), lambda s: InMemoryStore(s, "local"))


FAMILIES: dict[str, Callable[[Settings, FakeCloud], Stack]] = {"test": testing_family, "dev": dev_family}


def stack_from_functions(settings: Settings, cloud: FakeCloud | None = None) -> Stack:
    try:
        make = FAMILIES[settings.env]
    except KeyError:
        raise ValueError(f"no family for {settings.env!r}") from None
    return make(settings, cloud or FakeCloud())


# ---------------------------------------------------------------- registering by subclassing

class Registered(StackFactory):
    """Subclass with a keyword and you're registered: `class Laptop(Registered, env="laptop")`."""

    registry: dict[str, type["Registered"]] = {}

    def __init_subclass__(cls, env: str | None = None, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if env is not None:
            cls.name = env
            Registered.registry[env] = cls
