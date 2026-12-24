"""What an eval runs on: test cases, and a scripted model to run them against.

    Case        one test case: an id, what the model is given, and what we expect back
    Call        one call to the model, as the model saw it (system prompt, prompt, temperature, seed)
    ModelError  what a failed call raises (a timeout, a rate limit)
    FakeModel   a scripted model: replies by matching keys in the prompt, records every call, can be told to
                fail, and is a little less predictable when you turn the temperature up, like a real one
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: Any
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Call:
    system: str
    prompt: str
    temperature: float
    seed: int | None


class ModelError(Exception):
    """A call that didn't come back: a timeout, a rate limit, a 500."""


class FakeModel:
    """Replies with the script entry whose key appears in the prompt (first match wins).

    A script entry is either a reply, or a pair (usual reply, other reply). At temperature 0 the model
    always gives the usual one. Above 0 it sometimes gives the other one, more often the hotter it runs.
    With a seed, that choice is the same every time for the same prompt; without one, it isn't.
    Keys in `fail_on` raise ModelError instead.
    """

    def __init__(self, script: dict[str, Any], *, fail_on: tuple[str, ...] = (), default: str = "I'm not sure.",
                 rng_seed: int = 7) -> None:
        self.script = dict(script)
        self.fail_on = tuple(fail_on)
        self.default = default
        self.calls: list[Call] = []
        self._rng = random.Random(rng_seed)  # stands in for the noise of an unseeded call

    def complete(self, prompt: str, *, system: str = "", temperature: float = 0.0, seed: int | None = None) -> str:
        self.calls.append(Call(system, prompt, temperature, seed))
        for key in self.fail_on:
            if key in prompt:
                raise ModelError(f"timed out after 30s ({key})")
        for key, reply in self.script.items():
            if key in prompt:
                if isinstance(reply, tuple):
                    usual, other = reply
                    if temperature > 0:
                        rng = random.Random(f"{seed}:{prompt}") if seed is not None else self._rng
                        if rng.random() < temperature * 0.6:
                            return other
                    return usual
                return reply
        return self.default
