"""The smallest adapters: functions, in both directions.

In Python an adapter doesn't have to be a class. If the thing you have is a function, and the
interface you need has one method, a small wrapper is the whole pattern.
"""
from __future__ import annotations

from collections.abc import Callable

from decorator.llm import BadRequest, LLMClient, Request, Response, count_tokens


class FunctionClient:
    """Adapts a plain `prompt -> text` function (a local model, a test stub, a rules engine) to
    the LLMClient interface. Token counts are estimated, because the function doesn't give any."""

    def __init__(self, fn: Callable[[str], str], name: str = "function") -> None:
        self.fn, self.name = fn, name

    def complete(self, request: Request) -> Response:
        if not request.prompt.strip():
            raise BadRequest("prompt is empty")
        prompt = f"{request.system}\n\n{request.prompt}" if request.system else request.prompt
        text = " ".join(self.fn(prompt).split(" ")[: request.max_tokens])
        return Response(text=text, model=self.name, input_tokens=count_tokens(prompt), output_tokens=count_tokens(text))


def as_function(client: LLMClient, **defaults) -> Callable[[str], str]:
    """The other direction: hand an LLMClient to a library that wants a `prompt -> str` callable.
    `defaults` are Request fields (model, system, temperature, max_tokens) used on every call."""

    def ask(prompt: str) -> str:
        return client.complete(Request(prompt, **defaults)).text

    ask.__name__ = f"ask_{type(client).__name__}"
    return ask
