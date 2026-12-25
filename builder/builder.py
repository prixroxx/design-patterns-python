"""The builder: a chat request, one named step at a time, checked as a whole at the end.

Two kinds of checking, in two places:

* **Each step checks its own argument, straight away.** `temperature(5)` raises on that line,
  because 5 is wrong whatever else the request holds.
* **build() checks the combinations, once everything is known.** A forced tool that doesn't
  exist, max_tokens over the model's limit, JSON output on a model that can't do it: none of
  these is wrong on its own line, because the tool might be added later, or the model changed.
  So build() looks at the whole request and reports *every* problem at once, before anything
  is sent, in the module that built it.

The builder is mutable and cheap, like most builders: every step changes it and returns it, so
the steps chain. That makes it easy to misuse in one way (keeping one builder around and
building from it twice, see the traps in the post), so presets hand out a new builder every
call, and copy() gives you an independent one.
"""
from __future__ import annotations

import copy
from types import MappingProxyType
from typing import Iterable, Mapping

from .provider import MAX_STOP, MODELS, payload_tokens
from .request import ChatRequest, JsonOutput, Message, Tool, ToolChoice, freeze

MAX_RETRIES = 10
MAX_TIMEOUT = 600.0


class InvalidRequest(ValueError):
    """build() found problems. All of them are in `problems`, one line each."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"{len(self.problems)} problem{'s' if len(self.problems) != 1 else ''} with this request:\n{lines}")


class RequestBuilder:
    """Build a ChatRequest step by step:

        request = (RequestBuilder("small")
                   .system("You are the support assistant for Layer by Layer.")
                   .user("Where is order #48213?")
                   .tool(LOOKUP_ORDER).force_tool("lookup_order")
                   .max_tokens(300).timeout(30).retries(2)
                   .build())
    """

    def __init__(self, model: str | None = None) -> None:
        self._model = model
        self._system: list[str] = []
        self._messages: list[Message] = []
        self._max_tokens: int | None = None
        self._temperature: float | None = None
        self._top_p: float | None = None
        self._stop: list[str] = []
        self._tools: dict[str, Tool] = {}  # by name, in the order added
        self._choice: ToolChoice | None = None
        self._output: JsonOutput | None = None
        self._metadata: dict = {}
        self._timeout = 30.0
        self._retries = 2

    # ------------------------------------------------------------ the steps

    def model(self, name: str) -> RequestBuilder:
        self._model = name
        return self

    def system(self, text: str) -> RequestBuilder:
        """Add a paragraph to the system prompt. Presets add theirs; you can add yours after."""
        if not text.strip():
            raise ValueError("system: empty text")
        self._system.append(text.strip())
        return self

    def user(self, text: str) -> RequestBuilder:
        return self._add("user", text)

    def assistant(self, text: str) -> RequestBuilder:
        return self._add("assistant", text)

    def tool_result(self, name: str, content: str) -> RequestBuilder:
        """What a tool said, to send back to the model on the next turn."""
        return self._add("tool", f"[{name}] {content}")

    def _add(self, role: str, text: str) -> RequestBuilder:
        if not text.strip():
            raise ValueError(f"{role}: empty message")
        self._messages.append(Message(role, text))
        return self

    def max_tokens(self, n: int) -> RequestBuilder:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"max_tokens: {n!r} is not a whole number of at least 1")
        self._max_tokens = n
        return self

    def temperature(self, t: float) -> RequestBuilder:
        if not 0 <= t <= 2:
            raise ValueError(f"temperature: {t} is outside 0 to 2")
        self._temperature = float(t)
        return self

    def top_p(self, p: float) -> RequestBuilder:
        if not 0 < p <= 1:
            raise ValueError(f"top_p: {p} is outside 0 to 1")
        self._top_p = float(p)
        return self

    def stop(self, *sequences: str) -> RequestBuilder:
        if len(self._stop) + len(sequences) > MAX_STOP:
            raise ValueError(f"stop: at most {MAX_STOP} sequences")
        self._stop.extend(sequences)
        return self

    def tool(self, tool: Tool) -> RequestBuilder:
        if tool.name in self._tools:
            raise ValueError(f"tool: {tool.name!r} added twice")
        self._tools[tool.name] = tool
        return self

    def tools(self, tools: Iterable[Tool]) -> RequestBuilder:
        for t in tools:
            self.tool(t)
        return self

    def force_tool(self, name: str) -> RequestBuilder:
        """The model must call this tool. Checked in build(): the tool may be added after this step."""
        self._choice = ToolChoice("tool", name)
        return self

    def require_tool(self) -> RequestBuilder:
        """The model must call one of the tools, its choice which."""
        self._choice = ToolChoice("any")
        return self

    def no_tools(self) -> RequestBuilder:
        """Tools stay listed (so the conversation makes sense), but this turn may not call one."""
        self._choice = ToolChoice("none")
        return self

    def json_output(self, schema: Mapping, *, name: str) -> RequestBuilder:
        """Hold the reply to this schema. The format and the schema are one step, so you can't
        set one and forget the other."""
        if schema.get("type") != "object" or "properties" not in schema:
            raise ValueError("json_output: the schema must be an object with properties")
        self._output = JsonOutput(name, schema)
        return self

    def tag(self, **values: str) -> RequestBuilder:
        """Metadata for logs and billing. Never sent to the model itself."""
        self._metadata.update(values)
        return self

    def timeout(self, seconds: float) -> RequestBuilder:
        if not 0 < seconds <= MAX_TIMEOUT:
            raise ValueError(f"timeout: {seconds}s is outside 0 to {MAX_TIMEOUT:g}s")
        self._timeout = float(seconds)
        return self

    def retries(self, n: int) -> RequestBuilder:
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= MAX_RETRIES:
            hint = f" (did you mean timeout({n})?)" if isinstance(n, int) and n > MAX_RETRIES else ""
            raise ValueError(f"retries: {n!r} is outside 0 to {MAX_RETRIES}{hint}")
        self._retries = n
        return self

    def prompt(self, prompt) -> RequestBuilder:
        """Take a finished Prompt from PromptBuilder: its system text and its messages, in order."""
        self.system(prompt.system)
        for m in prompt.messages:
            self._add(m.role, m.content)
        return self

    # ------------------------------------------------------------ copies and variations

    def copy(self) -> RequestBuilder:
        """An independent builder with the same steps so far. Change one; the other doesn't move.
        The containers are copied; what's in them (messages, tools, the schema) is frozen, so it
        can be shared safely, which is also why this doesn't need copy.deepcopy()."""
        new = copy.copy(self)
        new._system, new._messages, new._stop = list(self._system), list(self._messages), list(self._stop)
        new._tools, new._metadata = dict(self._tools), dict(self._metadata)
        return new

    @classmethod
    def from_request(cls, request: ChatRequest) -> RequestBuilder:
        """A builder that starts where a finished request ends, for a variation that is re-checked."""
        b = cls(request.model)
        b._system = [request.system] if request.system else []
        b._messages = list(request.messages)
        b._max_tokens, b._temperature, b._top_p = request.max_tokens, request.temperature, request.top_p
        b._stop = list(request.stop)
        b._tools = {t.name: t for t in request.tools}
        b._choice, b._output = request.tool_choice, request.output
        b._metadata = dict(request.metadata)
        b._timeout, b._retries = request.timeout, request.retries
        return b

    # ------------------------------------------------------------ finishing

    def _draft(self) -> ChatRequest:
        """The request as it stands, unchecked."""
        return ChatRequest(
            model=self._model or "",
            messages=tuple(self._messages),
            max_tokens=self._max_tokens or 0,
            system="\n\n".join(self._system),
            temperature=self._temperature,
            top_p=self._top_p,
            stop=tuple(self._stop),
            tools=tuple(self._tools.values()),
            tool_choice=self._choice,
            output=self._output,
            metadata=MappingProxyType(dict(freeze(self._metadata))),
            timeout=self._timeout,
            retries=self._retries,
        )

    def problems(self) -> list[str]:
        """Everything build() would refuse, without raising. The provider's rules first, then ours."""
        out = []
        info = MODELS.get(self._model or "")
        if not self._model:
            out.append("model: not set")
        elif info is None:
            out.append(f"model: unknown model {self._model!r} (known: {', '.join(MODELS)})")
        if not any(m.role == "user" for m in self._messages):
            out.append("messages: no user message")
        elif self._messages[0].role != "user":
            out.append("messages: the first message must be from the user")
        if self._max_tokens is None:
            out.append("max_tokens: not set (every request needs a ceiling on what it can cost)")
        elif info and self._max_tokens > info.max_output:
            out.append(f"max_tokens: {self._max_tokens} is more than {self._model} allows ({info.max_output})")
        if self._tools and info and not info.tools:
            out.append(f"tools: {self._model} can't call tools")
        c = self._choice
        if c and c.type in ("any", "tool") and not self._tools:
            out.append(f"tool_choice: {'force_tool(' + repr(c.name) + ')' if c.name else 'require_tool()'} but no tools were added")
        elif c and c.type == "tool" and c.name not in self._tools:
            out.append(f"tool_choice: force_tool({c.name!r}) but the tools are {', '.join(self._tools)}")
        if self._output and info and not info.json_schema:
            out.append(f"json_output: {self._model} can't follow a JSON schema")
        # our own rules, stricter than the provider's
        if self._output and c and c.type in ("any", "tool"):
            out.append("json_output and a forced tool: one reply can't be both a tool call and the JSON")
        if self._temperature is not None and self._top_p is not None:
            out.append("temperature and top_p: set one, not both")
        if info and self._max_tokens and self._messages:
            used = payload_tokens(self._draft().to_payload())
            if used + self._max_tokens > info.context:
                out.append(f"context: about {used} tokens of prompt plus max_tokens {self._max_tokens} "
                           f"is more than {self._model}'s {info.context}")
        return out

    def build(self) -> ChatRequest:
        """The finished, frozen request, or InvalidRequest listing every problem."""
        problems = self.problems()
        if problems:
            raise InvalidRequest(problems)
        return self._draft()

    def describe(self) -> list[tuple[str, str]]:
        """What's been set so far, as (field, short value), for logs and for the post's animation."""
        rows = []
        if self._model:
            rows.append(("model", self._model))
        if self._system:
            rows.append(("system", f"{sum(len(s) for s in self._system)} chars"))
        if self._messages:
            rows.append(("messages", ", ".join(m.role for m in self._messages)))
        if self._tools:
            rows.append(("tools", ", ".join(self._tools)))
        if self._choice:
            rows.append(("tool_choice", self._choice.name or self._choice.type))
        if self._output:
            rows.append(("json_output", self._output.name))
        if self._temperature is not None:
            rows.append(("temperature", f"{self._temperature:g}"))
        if self._top_p is not None:
            rows.append(("top_p", f"{self._top_p:g}"))
        if self._max_tokens is not None:
            rows.append(("max_tokens", str(self._max_tokens)))
        if self._stop:
            rows.append(("stop", ", ".join(repr(s) for s in self._stop)))
        if self._metadata:
            rows.append(("metadata", ", ".join(self._metadata)))
        rows.append(("timeout", f"{self._timeout:g}s"))
        rows.append(("retries", str(self._retries)))
        return rows
