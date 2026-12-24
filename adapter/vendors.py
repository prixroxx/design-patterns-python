"""The adaptees: three fake model SDKs, each with its own idea of what a chat call looks like.

They are offline, deterministic stand-ins, shaped like three real APIs as of late 2026, and
simplified a lot:

- `ChatCompletionsSDK` is shaped like OpenAI's Chat Completions: the system prompt is a message
  with role "system", the reply is in `choices[0].message.content`, token counts are
  `prompt_tokens` and `completion_tokens`, a cut-off reply has finish_reason "length", and the
  output limit is `max_completion_tokens`.
- `MessagesSDK` is shaped like Anthropic's Messages API: the system prompt is a separate
  argument, `max_tokens` is required, the reply is a list of content blocks, token counts are
  `input_tokens` and `output_tokens`, a cut-off reply has stop_reason "max_tokens", temperature
  runs from 0 to 1, and "overloaded" is HTTP 529.
- `GenerateContentSDK` is shaped like Google's Gemini API: messages are "contents" with "parts",
  the model's role is "model", the system prompt and limits go in a config, token counts are
  `prompt_token_count` and `candidates_token_count`, rate limits come back as 429
  RESOURCE_EXHAUSTED with the wait as a string like "2s" in the error details, and a reply can be
  withheld with finish_reason "SAFETY".

None of them knows about `decorator.llm`. That's the point: they're someone else's code.
Each takes the same kind of script: `answers` (prompt to reply), `failures` (exceptions of the
SDK's own types to raise, one per call, None for "works"), and an optional fake `clock` and
`latency` so traces have times in them. Each records `calls`.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


def _words(text: str) -> int:
    return len(text.split())


class _Brain:
    """The shared fake model behind all three SDKs, so the same question gets the same answer."""

    def __init__(self, answers: dict[str, str] | None, failures: Iterable[Exception | None],
                 clock: Any = None, latency: float = 0.0) -> None:
        self.answers = dict(answers or {})
        self.failures = list(failures)
        self.clock, self.latency = clock, latency
        self.calls: list[dict[str, Any]] = []

    def call(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        if self.clock is not None:
            self.clock.t += self.latency  # a FakeTime from decorator.llm: the network takes a while
        failure = self.failures.pop(0) if self.failures else None
        if failure is not None:
            raise failure

    def reply(self, prompt: str, system: str, temperature: float, limit: int) -> tuple[str, int, int, bool]:
        """(text, input tokens, output tokens, cut off?)."""
        text = self.answers.get(prompt, f"You asked: {prompt}")
        if system:
            text = f"[{system}] {text}"
        if temperature > 0:
            text += f" (riffing at temperature {temperature:g})"
        words = text.split(" ")
        cut = len(words) > limit
        words = words[:limit]
        return " ".join(words), _words(f"{system} {prompt}"), len(words), cut


# ======================================================================== 1. Chat Completions shape

class OpenAIStyleError(Exception):
    def __init__(self, message: str, status_code: int, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code, self.headers = status_code, dict(headers or {})


class OpenAIRateLimitError(OpenAIStyleError):
    def __init__(self, message: str = "Rate limit reached", retry_after: str | None = None) -> None:
        super().__init__(message, 429, {"retry-after": retry_after} if retry_after else {})


class OpenAIBadRequestError(OpenAIStyleError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 400)


class OpenAIConnectionError(Exception):
    """No status code at all: the request never got an answer."""


@dataclass
class ChatMessage:
    role: str
    content: str | None


@dataclass
class Choice:
    index: int
    message: ChatMessage
    finish_reason: str


@dataclass
class CompletionUsage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ChatCompletion:
    id: str
    model: str
    choices: list[Choice]
    usage: CompletionUsage


class ChatCompletionsSDK:
    """`sdk.chat.completions.create(model=..., messages=[...])`, like the real one, nesting and all."""

    def __init__(self, answers: dict[str, str] | None = None, failures: Iterable[Exception | None] = (),
                 clock: Any = None, latency: float = 0.0) -> None:
        self._brain = _Brain(answers, failures, clock, latency)
        self.chat = self.completions = self  # so sdk.chat.completions.create(...) works

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._brain.calls

    def create(self, *, model: str, messages: list[dict[str, str]], temperature: float = 1.0,
               max_completion_tokens: int | None = None) -> ChatCompletion:
        self._brain.call(model=model, messages=messages, temperature=temperature,
                         max_completion_tokens=max_completion_tokens)
        if not 0 <= temperature <= 2:
            raise OpenAIBadRequestError(f"temperature must be between 0 and 2, got {temperature}")
        system = " ".join(m["content"] for m in messages if m["role"] == "system")
        user = [m["content"] for m in messages if m["role"] == "user"]
        if not user or not user[-1].strip():
            raise OpenAIBadRequestError("messages must end with a non-empty user message")
        text, n_in, n_out, cut = self._brain.reply(user[-1], system, temperature, max_completion_tokens or 4096)
        return ChatCompletion(
            id=f"chatcmpl-{len(self.calls)}", model=model,
            choices=[Choice(0, ChatMessage("assistant", text), "length" if cut else "stop")],
            usage=CompletionUsage(n_in, n_out),
        )


# ======================================================================== 2. Messages shape

class AnthropicStyleError(Exception):
    def __init__(self, message: str, status_code: int, error_type: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code, self.type, self.headers = status_code, error_type, dict(headers or {})


def overloaded() -> AnthropicStyleError:
    return AnthropicStyleError("Overloaded", 529, "overloaded_error")


def anthropic_rate_limited(retry_after: str | None = "1") -> AnthropicStyleError:
    return AnthropicStyleError("Rate limited", 429, "rate_limit_error", {"retry-after": retry_after} if retry_after else {})


def anthropic_bad_request(message: str) -> AnthropicStyleError:
    return AnthropicStyleError(message, 400, "invalid_request_error")


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class MessagesUsage:
    input_tokens: int
    output_tokens: int


@dataclass
class AnthropicMessage:
    id: str
    model: str
    role: str
    content: list[TextBlock]
    stop_reason: str
    usage: MessagesUsage


class MessagesSDK:
    """`sdk.messages.create(model=..., max_tokens=..., system=..., messages=[...])`."""

    def __init__(self, answers: dict[str, str] | None = None, failures: Iterable[Exception | None] = (),
                 clock: Any = None, latency: float = 0.0) -> None:
        self._brain = _Brain(answers, failures, clock, latency)
        self.messages = self

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._brain.calls

    def create(self, *, model: str, max_tokens: int, messages: list[dict[str, str]], system: str | None = None,
               temperature: float = 1.0) -> AnthropicMessage:
        self._brain.call(model=model, max_tokens=max_tokens, messages=messages, system=system, temperature=temperature)
        if not 0 <= temperature <= 1:
            raise anthropic_bad_request(f"temperature: must be between 0 and 1, got {temperature}")
        if any(m["role"] not in ("user", "assistant") for m in messages):
            raise anthropic_bad_request("messages: roles must be 'user' or 'assistant'; use the system parameter")
        if not messages or not messages[-1]["content"].strip():
            raise anthropic_bad_request("messages: the last message must be non-empty user content")
        text, n_in, n_out, cut = self._brain.reply(messages[-1]["content"], system or "", temperature, max_tokens)
        return AnthropicMessage(
            id=f"msg_{len(self.calls)}", model=model, role="assistant",
            content=[TextBlock(text)], stop_reason="max_tokens" if cut else "end_turn",
            usage=MessagesUsage(n_in, n_out),
        )


# ======================================================================== 3. Generate Content shape

class GeminiStyleError(Exception):
    """Like Google's APIError: an HTTP code, a status string, and a list of detail dicts."""

    def __init__(self, code: int, status: str, message: str, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(f"{code} {status}. {message}")
        self.code, self.status, self.message, self.details = code, status, message, list(details or [])


def resource_exhausted(retry_delay: str | None = "2s") -> GeminiStyleError:
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}] if retry_delay else []
    return GeminiStyleError(429, "RESOURCE_EXHAUSTED", "Resource has been exhausted (e.g. check quota).", details)


def unavailable() -> GeminiStyleError:
    return GeminiStyleError(503, "UNAVAILABLE", "The model is overloaded. Please try again later.")


def invalid_argument(message: str) -> GeminiStyleError:
    return GeminiStyleError(400, "INVALID_ARGUMENT", message)


@dataclass
class Part:
    text: str


@dataclass
class Content:
    role: str
    parts: list[Part] = field(default_factory=list)


@dataclass
class Candidate:
    content: Content
    finish_reason: str


@dataclass
class UsageMetadata:
    prompt_token_count: int
    candidates_token_count: int


@dataclass
class GenerateContentResponse:
    candidates: list[Candidate]
    usage_metadata: UsageMetadata
    model_version: str

    @property
    def text(self) -> str | None:
        """Like the real SDK's convenience property: None when there's nothing to read."""
        if not self.candidates or not self.candidates[0].content.parts:
            return None
        return "".join(p.text for p in self.candidates[0].content.parts)


class GenerateContentSDK:
    """`sdk.models.generate_content(model=..., contents=[...], config={...})`.

    `blocked` is a set of prompts this fake refuses to answer, finishing with "SAFETY".
    """

    def __init__(self, answers: dict[str, str] | None = None, failures: Iterable[Exception | None] = (),
                 blocked: Iterable[str] = (), clock: Any = None, latency: float = 0.0) -> None:
        self._brain = _Brain(answers, failures, clock, latency)
        self.blocked = set(blocked)
        self.models = self

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._brain.calls

    def generate_content(self, *, model: str, contents: list[dict[str, Any]],
                         config: dict[str, Any] | None = None) -> GenerateContentResponse:
        config = dict(config or {})
        self._brain.call(model=model, contents=contents, config=config)
        temperature = config.get("temperature", 1.0)
        if not 0 <= temperature <= 2:
            raise invalid_argument(f"temperature must be in [0.0, 2.0], got {temperature}")
        if not contents or contents[-1]["role"] != "user":
            raise invalid_argument("contents must end with a user turn")
        prompt = "".join(p["text"] for p in contents[-1]["parts"])
        if not prompt.strip():
            raise invalid_argument("contents: text parts must not be empty")
        n_in = _words(f"{config.get('system_instruction', '')} {prompt}")
        if prompt in self.blocked:
            return GenerateContentResponse([Candidate(Content("model", []), "SAFETY")], UsageMetadata(n_in, 0), model)
        text, n_in, n_out, cut = self._brain.reply(prompt, config.get("system_instruction", ""), temperature,
                                                   config.get("max_output_tokens", 8192))
        return GenerateContentResponse(
            candidates=[Candidate(Content("model", [Part(text)]), "MAX_TOKENS" if cut else "STOP")],
            usage_metadata=UsageMetadata(n_in, n_out), model_version=model,
        )
