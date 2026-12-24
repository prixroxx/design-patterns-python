"""The composites: things made of other components, which are components themselves.

    Agent      a model in a loop. It sees its children only as Specs, picks one to call, reads the
               answer, and repeats until it has a final answer. Its own Spec takes one argument, `task`,
               so a parent agent calls it exactly as it would call a tool ("agents as tools").
    Parallel   no model at all: gives the same arguments to every child and joins their answers.
               A second kind of composite, to show the pattern isn't one class.

The model here is a `Planner`: anything with `decide(task, specs, history) -> Call | Final`. The demo
uses `ScriptedPlanner`, which follows a script, so runs are repeatable and the tests don't need a network.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from .parts import Component, Context, CycleError, Result, Spec, TooManySteps, Usage


@dataclass(frozen=True)
class Call:
    name: str
    args: dict


@dataclass(frozen=True)
class Final:
    text: str


class Planner(Protocol):
    def decide(self, task: str, specs: list[Spec], history: list[tuple[Call, str]]) -> Call | Final: ...


class ScriptedPlanner:
    """A pretend model that plays a script, one move per turn.

    In a move, "{task}" becomes the task, "{last}" the last answer, and "{name}" the answer from the
    child called `name` (so a Final can quote what the team found). It checks each Call against the
    Specs it was shown, the way a real tool-calling API would refuse a tool it was never given.
    """

    def __init__(self, script: Iterable[Call | Final]) -> None:
        self.script = list(script)
        self.seen: list[list[Spec]] = []

    def decide(self, task, specs, history):
        self.seen.append(list(specs))
        move = self.script[min(len(history), len(self.script) - 1)]
        values = {"task": task, "last": history[-1][1] if history else ""}
        values.update({call.name: out for call, out in history})
        if isinstance(move, Final):
            return Final(move.text.format_map(_Missing(values)))
        offered = {s.name for s in specs}
        if move.name not in offered:
            raise ValueError(f"script calls {move.name!r}, but the model was only offered {sorted(offered)}")
        return Call(move.name, {k: str(v).format_map(_Missing(values)) for k, v in move.args.items()})


class _Missing(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def prompt_tokens(task: str, specs: list[Spec], history: list[tuple[Call, str]]) -> int:
    """A rough, repeatable token count: words in the task, the tool list and the conversation so far."""
    words = task.split() + [w for s in specs for w in s.line().split()]
    for call, out in history:
        words += [call.name, *map(str, call.args.values()), *out.split()]
    return round(len(words) * 1.3)


class Composite(Component):
    """What every composite shares: an ordered set of children with unique names, and safe adding."""

    def __init__(self, name: str, description: str, children: Iterable[Component] = ()) -> None:
        self.name, self.description = name, description
        self._children: list[Component] = []
        for child in children:
            self.add(child)

    def children(self) -> tuple[Component, ...]:
        return tuple(self._children)

    def add(self, child: Component) -> Composite:
        if any(c.name == child.name for c in self._children):
            raise ValueError(f"{self.name} already has a child called {child.name!r}")
        if child is self or any(node is self for _, node in child.walk()):
            raise CycleError(f"adding {child.name!r} to {self.name!r} would make a loop", (self.name, child.name))
        self._children.append(child)
        return self

    def remove(self, name: str) -> Component:
        for i, c in enumerate(self._children):
            if c.name == name:
                return self._children.pop(i)
        raise KeyError(name)

    def child(self, name: str) -> Component | None:
        return next((c for c in self._children if c.name == name), None)


class Agent(Composite):
    kind = "agent"

    def __init__(self, name: str, description: str, planner: Planner, children: Iterable[Component] = (),
                 *, usd_per_1k: float = 0.002) -> None:
        super().__init__(name, description, children)
        self.planner = planner
        self.usd_per_1k = usd_per_1k

    def spec(self) -> Spec:
        return Spec(self.name, self.description, ("task",))

    def run(self, args: dict, ctx: Context) -> Result:
        task = args.get("task", "")
        specs = [c.spec() for c in self._children]  # all the model ever learns about its children
        history: list[tuple[Call, str]] = []
        total = Usage()
        for _ in range(ctx.budget.max_steps):
            tokens = prompt_tokens(task, specs, history)
            own = Usage(model_calls=1, tokens=tokens, usd=round(tokens * self.usd_per_1k / 1000, 6))
            ctx.charge(own)
            total += own
            move = self.planner.decide(task, specs, history)
            if isinstance(move, Final):
                return Result(move.text, total)
            child = self.child(move.name)
            if child is None:
                history.append((move, f"error: there is no tool called {move.name!r}"))
                continue
            result = child.invoke(move.args, ctx.child(child.name))  # tool or agent: same call
            total += result.usage
            history.append((move, result.output))
        raise TooManySteps(f"no final answer after {ctx.budget.max_steps} steps", ctx.path)


class Parallel(Composite):
    kind = "parallel"

    def __init__(self, name: str, description: str, children: Iterable[Component] = (), *,
                 params: tuple[str, ...] = ("task",), join: Callable[[dict[str, str]], str] | None = None) -> None:
        super().__init__(name, description, children)
        self.params = params
        self.join = join or (lambda answers: "\n".join(f"{k}: {v}" for k, v in answers.items()))

    def spec(self) -> Spec:
        return Spec(self.name, self.description, self.params)

    def run(self, args: dict, ctx: Context) -> Result:
        answers, total = {}, Usage()
        for child in self._children:  # one after another here; asyncio.gather in real life
            result = child.invoke(args, ctx.child(child.name))
            answers[child.name] = result.output
            total += result.usage
        return Result(self.join(answers), total)
