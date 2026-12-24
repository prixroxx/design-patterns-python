"""Where we start: one function that knows all three SDKs, with a branch for each.

It's how multi-provider code usually begins. One provider, then a second "just for this
customer", then a third because it's cheaper for summaries. Every caller passes a provider name,
every new feature (a system prompt, a token limit) gets added to each branch by hand, and the
error handling was written for the first provider and pasted under the others.

The characterisation tests in tests/test_adapter.py found two bugs here. Both are real-world ones.
"""
from __future__ import annotations

from typing import Any

from decorator.llm import LLMError, RateLimited


def ask(provider: str, sdk: Any, prompt: str, system: str = "", model: str = "",
        temperature: float = 0.0, max_tokens: int = 256) -> dict[str, Any]:
    """Ask `provider` through its `sdk`. Returns {"text": ..., "tokens": ...}."""
    try:
        if provider == "openai":
            messages = [{"role": "user", "content": prompt}]
            if system:
                messages.insert(0, {"role": "system", "content": system})
            r = sdk.chat.completions.create(model=model or "gpt-fake-mini", messages=messages,
                                            temperature=temperature, max_completion_tokens=max_tokens)
            return {"text": r.choices[0].message.content,
                    "tokens": r.usage.prompt_tokens + r.usage.completion_tokens}
        elif provider == "anthropic":
            r = sdk.messages.create(model=model or "claude-fake-small", max_tokens=max_tokens,
                                    system=system or None, temperature=temperature,
                                    messages=[{"role": "user", "content": prompt}])
            return {"text": r.content[0].text,
                    "tokens": r.usage.input_tokens + r.usage.output_tokens}
        elif provider == "gemini":
            r = sdk.models.generate_content(
                model=model or "gemini-fake-flash",
                contents=[{"role": "user", "parts": [{"text": prompt}]}],
                config={"temperature": temperature, "max_output_tokens": max_tokens},
            )
            return {"text": r.text,
                    "tokens": r.usage_metadata.prompt_token_count + r.usage_metadata.candidates_token_count}
        else:
            raise ValueError(f"unknown provider {provider!r}")
    except ValueError:
        raise
    except Exception as e:
        # written for the first provider, which puts the status on .status_code
        if getattr(e, "status_code", None) == 429:
            raise RateLimited(str(e)) from e
        raise LLMError(str(e)) from e
