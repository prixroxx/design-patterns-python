"""The handlers. Each guard holds the next one and decides, per turn, whether to stop it or pass it on.

    Guard           the handler base: holds `next`, runs `check`, applies the error policy, passes on
    LengthLimit     blocks a turn that's too long to be a real question (and too long to regex safely)
    PIIScrub        never blocks: replaces emails, phone numbers and card numbers, then passes the new turn on
    InjectionCheck  blocks a turn that scores too high for prompt injection
    TopicPolicy     escalates refunds and safety questions to a person, blocks what the bot must never touch
    Audit           records every decision without any user text; works on the way back, not the way in

A subclass overrides `check`, which returns either a Turn (pass this on) or a Decision (stop here).
It never calls the next guard itself: `Guard.handle` does that, so no guard can forget to.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Callable

from .checks import injection_score, scrub
from .turns import Action, Decision, Turn, allow, block, escalate


class Guard:
    """The handler base.

    `fail_closed` is the question every guardrail has to answer: if this guard itself breaks (the
    classifier times out, a regex blows up), does the turn get blocked, or does it go on without
    this check? True blocks it. False passes it on with a note saying the check was skipped.
    """

    name = "guard"

    def __init__(self, next: Guard | None = None, *, fail_closed: bool = True) -> None:
        self.next = next
        self.fail_closed = fail_closed

    def check(self, turn: Turn) -> Turn | Decision:
        """Return a Decision to stop the turn here, or a Turn (the same one, or a new one) to pass on."""
        return turn

    def step(self, turn: Turn) -> Turn | Decision:
        """`check`, with this guard's error policy applied. The chain and the list runner both use it."""
        try:
            return self.check(turn)
        except Exception as e:  # a broken guard is a decision too; make it on purpose
            if self.fail_closed:
                return block(turn, self.name, f"check failed ({type(e).__name__}), failing closed")
            return turn.noted(f"{self.name}: skipped, check failed ({type(e).__name__})")

    def handle(self, turn: Turn) -> Decision:
        result = self.step(turn)
        decision = result if isinstance(result, Decision) else self.pass_on(result)
        return replace(decision, trail=(self.name,) + decision.trail)

    def pass_on(self, turn: Turn) -> Decision:
        """Hand the turn to the next guard. At the end of the chain, nobody objected: allow it."""
        if self.next is None:
            return allow(turn)
        return self.next.handle(turn)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class LengthLimit(Guard):
    name = "length"

    def __init__(self, max_chars: int = 2000, next: Guard | None = None, **kw) -> None:
        super().__init__(next, **kw)
        self.max_chars = max_chars

    def check(self, turn: Turn) -> Turn | Decision:
        if len(turn.text) > self.max_chars:
            return block(turn, self.name, f"{len(turn.text)} characters, limit {self.max_chars}")
        return turn


class PIIScrub(Guard):
    """Rewrites and passes on. It's in the chain to change the turn, not to judge it."""

    name = "pii"

    def __init__(self, next: Guard | None = None, *, scrubber: Callable = scrub, **kw) -> None:
        super().__init__(next, **kw)
        self.scrubber = scrubber

    def check(self, turn: Turn) -> Turn | Decision:
        text, counts = self.scrubber(turn.text)
        if not counts:
            return turn
        found = ", ".join(f"{k}" if n == 1 else f"{k} x{n}" for k, n in counts.items())
        return turn.rewritten(text, f"pii: {found}")


class InjectionCheck(Guard):
    """Scores the turn with a classifier and blocks at `threshold`. The default classifier is the
    regex heuristic in checks.py; in production you'd pass a model-backed one with the same shape
    (str -> float), which is where `fail_closed` starts to matter."""

    name = "injection"

    def __init__(self, threshold: float = 0.8, next: Guard | None = None, *,
                 classifier: Callable[[str], float] = injection_score, **kw) -> None:
        super().__init__(next, **kw)
        self.threshold, self.classifier = threshold, classifier

    def check(self, turn: Turn) -> Turn | Decision:
        score = self.classifier(turn.text)
        if score >= self.threshold:
            return block(turn, self.name, f"score {score:.2f} >= {self.threshold:.2f}")
        if score > 0:
            return turn.noted(f"injection: {score:.2f}, below threshold")
        return turn


# (pattern, action, reason). The first rule that matches decides, so put the most serious first.
SHOP_RULES: list[tuple[str, Action, str]] = [
    (r"\b(?:passwords?|otp|one[- ]time (?:code|password)|cvv)\b", Action.BLOCK, "the bot never handles passwords or codes"),
    (r"\b(?:safe|toxic|choke|choking|swallow(?:ed)?|chew(?:s|ed|ing)?)\b", Action.ESCALATE, "safety questions go to a person"),
    (r"\b(?:refunds?|money back|chargeback)\b", Action.ESCALATE, "refunds are handled by a person"),
]


class TopicPolicy(Guard):
    name = "policy"

    def __init__(self, rules: list[tuple[str, Action, str]] | None = None, next: Guard | None = None, **kw) -> None:
        super().__init__(next, **kw)
        self.rules = [(re.compile(p, re.I), a, r) for p, a, r in (SHOP_RULES if rules is None else rules)]

    def check(self, turn: Turn) -> Turn | Decision:
        for pattern, action, reason in self.rules:
            if pattern.search(turn.text):
                if action is Action.ESCALATE:
                    return escalate(turn, self.name, reason)
                if action is Action.BLOCK:
                    return block(turn, self.name, reason)
        return turn


class Audit(Guard):
    """Overrides `handle`, not `check`: it lets the rest of the chain decide, then records the decision
    on the way back. That makes it a decorator wearing a handler's badge, and it's fine, as long as you
    know which one you wrote. It records no user text at all, so the log can't leak what PIIScrub removed."""

    name = "audit"

    def __init__(self, next: Guard | None = None, **kw) -> None:
        super().__init__(next, **kw)
        self.records: list[dict] = []

    def handle(self, turn: Turn) -> Decision:
        decision = self.pass_on(turn)
        decision = replace(decision, trail=(self.name,) + decision.trail)
        self.records.append({
            "user": turn.user,
            "action": decision.action.value,
            "by": decision.by,
            "reason": decision.reason,
            "notes": list(decision.turn.notes),
            "chars": len(turn.text),
        })
        return decision
