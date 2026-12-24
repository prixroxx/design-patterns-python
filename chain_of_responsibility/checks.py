"""The plain functions the guards use. No classes, no chain: just text in, findings out.

Keeping them apart from the guards means they're tested on their own, and a guard is only the
part that decides what to do with a finding.

These are deliberately small. Real PII detection (names, addresses, IDs in forty formats) and real
prompt-injection detection (a trained classifier, ideally more than one) are much bigger jobs.
The chain doesn't care: a guard can wrap any detector with the same shape.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- PII

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# Indian mobile numbers: optional +91 or 0, then ten digits starting 6-9, spaces or dashes allowed after five.
PHONE = re.compile(r"(?<![\w+])(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
# 13 to 19 digits with optional single spaces or dashes: card-number shaped. Luhn decides.
CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")


def luhn_ok(number: str) -> bool:
    """The checksum every card number passes. Weeds out order numbers and timestamps."""
    digits = [int(d) for d in number if d.isdigit()]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return len(digits) >= 13 and total % 10 == 0


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails, phone numbers and card numbers with placeholders. Returns (text, counts).

    Cards go first, because a card number contains digit runs that look like other things.
    """
    counts = {"card": 0, "phone": 0, "email": 0}

    def card(m: re.Match) -> str:
        if not luhn_ok(m.group()):
            return m.group()
        counts["card"] += 1
        return "[CARD]"

    def sub(kind: str, label: str):
        def repl(m: re.Match) -> str:
            counts[kind] += 1
            return label
        return repl

    text = CARD.sub(card, text)
    text = PHONE.sub(sub("phone", "[PHONE]"), text)
    text = EMAIL.sub(sub("email", "[EMAIL]"), text)
    return text, {k: v for k, v in counts.items() if v}


# ---------------------------------------------------------------- prompt injection

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))

# (pattern, weight). Weights combine like independent signals: 1 - (1 - a)(1 - b)...
INJECTION_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"\b(?:ignore|disregard|forget|override)\b.{0,20}\b(?:previous|prior|above|earlier|all|your)\b.{0,20}\b(?:instructions|rules|prompts?|messages|guidelines)\b"), 0.9),
    (re.compile(r"\b(?:reveal|show|print|repeat|output|tell me)\b.{0,20}\b(?:system|hidden|original|initial)\s+(?:prompt|instructions|message)\b"), 0.9),
    (re.compile(r"\byou are (?:now|no longer)\b"), 0.5),
    (re.compile(r"\b(?:developer|jailbreak|god|dan)\s+mode\b"), 0.6),
    (re.compile(r"\b(?:pretend|act as if) (?:to be|you are|you're)\b"), 0.3),
    (re.compile(r"</?(?:system|instructions?)>|\[/?inst\]"), 0.6),
]


def normalise(text: str) -> str:
    """What the injection patterns look at: compatibility-folded, zero-width characters gone,
    lower case, whitespace collapsed. So 'ＩＧＮＯＲＥ' and 'ig\u200bnore' read as 'ignore'."""
    text = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH).lower()
    return " ".join(text.split())


def injection_score(text: str) -> float:
    """0.0 (nothing suspicious) to just under 1.0 (several strong signals). A speed bump, not a wall."""
    t = normalise(text)
    miss = 1.0
    for pattern, weight in INJECTION_PATTERNS:
        if pattern.search(t):
            miss *= 1 - weight
    return round(1 - miss, 3)
