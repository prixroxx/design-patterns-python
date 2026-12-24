"""The adapters: each one makes a vendor SDK look like the `LLMClient` from part 3.

Every adapter does the same four jobs, and only these four:

1. Translate the request: our `Request` into the SDK's arguments (where the system prompt goes,
   what the token limit is called, which model name to send).
2. Translate the response: the SDK's reply into our `Response` (where the text is, what the token
   counts are called, how "cut off" is spelt).
3. Translate the errors: the SDK's exceptions into ours, so `Retrying` from part 3 knows what is
   worth retrying and how long to wait. The original goes along as `__cause__`.
4. Refuse honestly: when our interface can say something the provider can't do, raise a clear
   `BadRequest` before spending a call, rather than quietly doing something else.

What they don't do: retries, caching, tracing, fallbacks. Those are decorators, and they work on
all three providers precisely because the adapters don't.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from decorator.llm import (
    BadRequest,
    LLMError,
    RateLimited,
    Request,
    Response,
    TransientError,
)

from . import vendors

# ---------------------------------------------------------------- what comes back, and what can go wrong

@dataclass(frozen=True)
class AdaptedResponse(Response):
    """A `Response` with two more fields, so it still works everywhere a Response does.

    `finish` is "stop" or "length" (cut off at the token limit); a withheld reply raises `Blocked`
    instead of coming back empty. `raw` is the SDK's own
    reply, for the day you need something the interface doesn't carry; it's left out of equality
    and repr, so two adapters giving the same answer compare equal.
    """

    provider: str = ""
    finish: str = "stop"
    raw: Any = field(default=None, compare=False, repr=False)


class AuthError(LLMError):
    """401 or 403: wrong key, or no access to that model. Retrying won't help; a person has to."""


class Blocked(BadRequest):
    """The provider answered, but withheld the reply (a safety filter). The same request gets the
    same refusal, so it's a BadRequest as far as `Retrying` is concerned."""


def classify(status: int | None, message: str, retry_after: float | None = None) -> LLMError:
    """One table for all three providers: an HTTP status to one of our errors."""
    if status is None or status in (408, 409) or status >= 500:
        return TransientError(message, retry_after=retry_after)
    if status == 429:
        return RateLimited(message, retry_after=retry_after)
    if status in (401, 403):
        return AuthError(message)
    if 400 <= status < 500:
        return BadRequest(message)
    return LLMError(message)


def seconds(value: str | None) -> float | None:
    """A Retry-After header ('2') or a Google duration ('2.5s') as seconds, or None."""
    if value is None:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s?\s*", str(value))
    return float(m.group(1)) if m else None


class ProviderAdapter:
    """What the three have in common: a name, an SDK, and model aliases.

    `models` maps names your code uses ("small", "large") to the provider's own model names.
    A name that isn't in the map is sent as it is, so you can still ask for a specific model.
    """

    name = "provider"

    def __init__(self, sdk: Any, models: dict[str, str] | None = None) -> None:
        self.sdk = sdk
        self.models = dict(models or {})

    def model_for(self, request: Request) -> str:
        return self.models.get(request.model, request.model)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({type(self.sdk).__name__})"


# ---------------------------------------------------------------- 1. Chat Completions shape

class ChatCompletionsAdapter(ProviderAdapter):
    name = "chat-completions"

    def complete(self, request: Request) -> Response:
        messages = [{"role": "user", "content": request.prompt}]
        if request.system:
            messages.insert(0, {"role": "system", "content": request.system})
        try:
            raw = self.sdk.chat.completions.create(
                model=self.model_for(request),
                messages=messages,
                temperature=request.temperature,
                max_completion_tokens=request.max_tokens,
            )
        except vendors.OpenAIStyleError as err:
            raise classify(err.status_code, str(err), seconds(err.headers.get("retry-after"))) from err
        except vendors.OpenAIConnectionError as err:
            raise TransientError(str(err) or "connection failed") from err
        choice = raw.choices[0]
        if choice.finish_reason == "content_filter":
            raise Blocked(f"{self.name} withheld the reply (content_filter)")
        return AdaptedResponse(
            text=choice.message.content or "",
            model=raw.model,
            input_tokens=raw.usage.prompt_tokens,
            output_tokens=raw.usage.completion_tokens,
            provider=self.name,
            finish="length" if choice.finish_reason == "length" else "stop",
            raw=raw,
        )


# ---------------------------------------------------------------- 2. Messages shape

class MessagesAdapter(ProviderAdapter):
    name = "messages"
    MAX_TEMPERATURE = 1.0

    def complete(self, request: Request) -> Response:
        if not 0 <= request.temperature <= self.MAX_TEMPERATURE:
            # Our interface allows 0 to 2; this provider allows 0 to 1. Halving would change what the
            # caller asked for without telling them, and clamping would too. Say no, before the call.
            raise BadRequest(f"temperature {request.temperature:g} is outside this provider's range of 0 to 1")
        kwargs: dict[str, Any] = dict(
            model=self.model_for(request),
            max_tokens=request.max_tokens,  # required by this API, so always sent
            messages=[{"role": "user", "content": request.prompt}],
            temperature=request.temperature,
        )
        if request.system:
            kwargs["system"] = request.system
        try:
            raw = self.sdk.messages.create(**kwargs)
        except vendors.AnthropicStyleError as err:
            raise classify(err.status_code, f"{err.type}: {err}", seconds(err.headers.get("retry-after"))) from err
        if raw.stop_reason == "refusal":
            raise Blocked(f"{self.name} withheld the reply (refusal)")
        return AdaptedResponse(
            text="".join(block.text for block in raw.content if block.type == "text"),
            model=raw.model,
            input_tokens=raw.usage.input_tokens,
            output_tokens=raw.usage.output_tokens,
            provider=self.name,
            finish="length" if raw.stop_reason == "max_tokens" else "stop",
            raw=raw,
        )


# ---------------------------------------------------------------- 3. Generate Content shape

class GenerateContentAdapter(ProviderAdapter):
    name = "generate-content"

    def complete(self, request: Request) -> Response:
        config: dict[str, Any] = {"temperature": request.temperature, "max_output_tokens": request.max_tokens}
        if request.system:
            config["system_instruction"] = request.system
        try:
            raw = self.sdk.models.generate_content(
                model=self.model_for(request),
                contents=[{"role": "user", "parts": [{"text": request.prompt}]}],
                config=config,
            )
        except vendors.GeminiStyleError as err:
            raise classify(err.code, f"{err.status}: {err.message}", self.retry_delay(err)) from err
        candidate = raw.candidates[0] if raw.candidates else None
        if candidate is None or candidate.finish_reason in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"):
            reason = candidate.finish_reason if candidate else "no candidates"
            raise Blocked(f"{self.name} withheld the reply ({reason})")
        return AdaptedResponse(
            text=raw.text or "",
            model=raw.model_version,
            input_tokens=raw.usage_metadata.prompt_token_count,
            output_tokens=raw.usage_metadata.candidates_token_count,
            provider=self.name,
            finish="length" if candidate.finish_reason == "MAX_TOKENS" else "stop",
            raw=raw,
        )

    @staticmethod
    def retry_delay(err: vendors.GeminiStyleError) -> float | None:
        """The wait, from a RetryInfo entry in the error's details (as "2s"), if there is one."""
        for detail in err.details:
            if detail.get("@type", "").endswith("google.rpc.RetryInfo"):
                return seconds(detail.get("retryDelay"))
        return None
