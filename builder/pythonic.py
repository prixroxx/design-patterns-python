"""What Python gives you before you need a builder, and where it stops.

Most "too many arguments" problems in Python are solved by three things in the language, not
by a pattern:

* keyword-only arguments (the `*` or `kw_only=True`), so nobody can pass fourteen values by position;
* a frozen dataclass with tuples and safe defaults, so nothing is shared by accident;
* `__post_init__` for the rules between fields, and `dataclasses.replace()` for variations,
  which re-runs `__post_init__`, so a variation is checked like the original.

`Settings` below is the request with all three, and no builder. It fixes three of before.py's
four bugs on its own. What it can't do is take its values a step at a time, from different
places, which is what the post's examples need. See the post's "when it's overkill" section.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .provider import MODELS


@dataclass(frozen=True, kw_only=True)
class Settings:
    """Everything about a request except its messages, which arrive one by one."""

    model: str
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    tool_names: tuple[str, ...] = ()
    forced_tool: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()
    timeout: float = 30.0
    retries: int = 2

    def __post_init__(self) -> None:
        info = MODELS.get(self.model)
        problems = []
        if info is None:
            problems.append(f"model: unknown model {self.model!r}")
        elif self.max_tokens > info.max_output:
            problems.append(f"max_tokens: {self.max_tokens} is more than {self.model} allows ({info.max_output})")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            problems.append(f"temperature: {self.temperature} is outside 0 to 2")
        if self.forced_tool and self.forced_tool not in self.tool_names:
            problems.append(f"forced_tool: {self.forced_tool!r} is not one of the tools")
        if not 0 <= self.retries <= 10:
            problems.append(f"retries: {self.retries} is outside 0 to 10")
        if problems:
            raise ValueError("; ".join(problems))
        if isinstance(self.stop, list):  # accept a list, keep a tuple
            object.__setattr__(self, "stop", tuple(self.stop))


BASE = Settings(model="small", max_tokens=400, temperature=0.2, timeout=20, retries=2)

# a variation: only what differs, and it's checked again
EXTRACT = replace(BASE, temperature=0.0, timeout=30, retries=3)
