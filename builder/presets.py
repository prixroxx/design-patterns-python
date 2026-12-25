"""The director's job, done the Python way: functions that run a known sequence of steps and hand
back the builder, so the caller can add the parts only it knows.

The Gang of Four's Director is a class that's given a builder and calls its steps in order. In
Python, a plain function that returns a fresh builder does the same job with less ceremony, and
one thing better: it returns a *new* builder every call, so no two requests share one.
"""
from __future__ import annotations

from typing import Mapping

from .builder import RequestBuilder
from .request import Tool

LOOKUP_ORDER = Tool(
    "lookup_order",
    "Look up an order by its number: status, items, delivery date.",
    {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
)

START_RETURN = Tool(
    "start_return",
    "Start a return or a replacement for an order. Only after the customer has asked for one.",
    {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
     "required": ["order_id", "reason"]},
)

SUPPORT_SYSTEM = ("You are the support assistant for Layer by Layer, a shop that sells 3D-printed toys. "
                  "Look orders up before you say anything about them.")

ORDER_ISSUE = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string"},
        "problem": {"type": "string", "enum": ["cracked", "missing", "late", "other"]},
        "wants": {"type": "string", "enum": ["refund", "replacement", "unsure"]},
        "email": {"type": "string"},
    },
    "required": ["order_id", "problem", "wants", "email"],
}


def support_agent(*, model: str = "small", user_id: str | None = None) -> RequestBuilder:
    """An agent turn with the shop's tools. The caller adds the conversation, and force_tool()
    if this turn must look something up first."""
    b = (RequestBuilder(model)
         .system(SUPPORT_SYSTEM)
         .tools([LOOKUP_ORDER, START_RETURN])
         .temperature(0.2)
         .max_tokens(400)
         .timeout(20)
         .retries(2))
    if user_id:
        b.tag(user_id=user_id)
    return b


def extract_json(schema: Mapping, *, name: str, model: str = "small") -> RequestBuilder:
    """Pull a fixed set of fields out of free text. Temperature 0, a schema, a short reply, and
    patience: extraction prompts are often long."""
    return (RequestBuilder(model)
            .system("Extract the fields from the customer's message. Reply with JSON only. "
                    "If a field isn't in the message, use an empty string.")
            .json_output(schema, name=name)
            .temperature(0)
            .max_tokens(400)
            .timeout(30)
            .retries(3))


def summarise(*, model: str = "large", words: int = 120) -> RequestBuilder:
    """A summary for the nightly report. Output is capped from the word count, at about 1.5
    tokens a word, so the cap follows the brief instead of a number someone guessed."""
    return (RequestBuilder(model)
            .system(f"Summarise the conversation for the support lead in at most {words} words.")
            .temperature(0.3)
            .max_tokens(int(words * 1.5) + 20)
            .timeout(60)
            .retries(1)
            .tag(job="nightly-summary"))
