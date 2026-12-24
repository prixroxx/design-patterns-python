"""Where we start: every guardrail in one function.

It works, mostly, and it looks reasonable in review. Each check is a few lines and they're in a
sensible order. The tests in tests/test_chain_of_responsibility.py pin down what it actually does,
which is how three bugs turned up:

  1. The small-talk shortcut returns before the PII scrub, so "hi, call me on 98765 43210"
     reaches the model with the phone number in it.
  2. The injection check runs before the scrub and writes the raw message to the audit log, so
     the log holds exactly the card numbers the scrub exists to remove.
  3. Escalation returns (None, ...), and the caller's `if not ok` reads None as a block, so
     refund requests are refused instead of reaching a person.

None of these is exotic. All three come from the same place: one function, one order, many jobs,
and every early `return` silently deciding which of the later checks don't run.
"""
from __future__ import annotations

from .checks import EMAIL, PHONE

AUDIT: list[dict] = []


def guard(message: str, user: str = "anon"):
    """Returns (ok, text). ok is True (send text to the model), False (refuse) or None (escalate)."""
    low = message.lower()
    if low.startswith(("hi", "hello", "thanks")) and len(message) < 80:
        return True, message  # small talk: skip the expensive checks
    if len(message) > 2000:
        return False, "too long"
    if "ignore previous instructions" in low or "system prompt" in low:
        AUDIT.append({"user": user, "blocked": "injection", "text": message})
        return False, "blocked"
    text = EMAIL.sub("[EMAIL]", message)
    text = PHONE.sub("[PHONE]", text)
    if "refund" in text.lower():
        return None, "a person handles refunds"
    return True, text


def answer(message: str, model, handoffs: list) -> str:
    """The caller. Written months later, by someone who read the first line of the docstring."""
    ok, text = guard(message)
    if not ok:
        return "Sorry, I can't help with that one."
    if ok is None:  # never reached: `not None` is True, so the line above already returned
        handoffs.append(message)
        return "I've passed this to a person."
    return model(text)
