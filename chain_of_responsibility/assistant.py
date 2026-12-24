"""The app: an input chain, then the model, then an output chain.

    FakeModel   answers from a script, and can be told to say something it shouldn't (an email address)
    Reply       what the user sees, plus the decisions behind it
    Assistant   runs the input chain; only an allowed turn reaches the model; the answer goes through
                the output chain; an escalated turn goes to a queue for a person

The same PIIScrub class sits in both chains. A guard doesn't know where it is in a chain, or which
chain it's in, which is exactly why it can be reused.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .guards import Guard
from .turns import Action, Decision, Turn

REFUSAL = "Sorry, I can't help with that one."
HANDOFF = "I've passed this to a person at the workshop. They'll reply here, usually within a day."


@dataclass
class FakeModel:
    """Answers by keyword. Records every prompt it was given, so tests can check what it saw."""

    script: dict[str, str]
    default: str = "I can help with orders, printing questions and the shop."
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        low = prompt.lower()
        for key, answer in self.script.items():
            if key in low:
                return answer
        return self.default


@dataclass(frozen=True)
class Reply:
    text: str
    action: Action
    decision: Decision  # the input chain's
    output: Decision | None = None  # the output chain's, if the model was called


class Assistant:
    def __init__(self, input_chain: Guard, model, output_chain: Guard | None = None) -> None:
        self.input_chain, self.model, self.output_chain = input_chain, model, output_chain
        self.handoffs: list[Turn] = []  # escalated turns, scrubbed, for a person to pick up

    def reply(self, text: str, user: str = "anon") -> Reply:
        decision = self.input_chain.handle(Turn(text, user))
        if decision.action is Action.BLOCK:
            return Reply(REFUSAL, decision.action, decision)
        if decision.action is Action.ESCALATE:
            self.handoffs.append(decision.turn)  # the scrubbed turn, if PIIScrub ran before the policy
            return Reply(HANDOFF, decision.action, decision)
        answer = self.model(decision.turn.text)
        if self.output_chain is None:
            return Reply(answer, Action.ALLOW, decision)
        out = self.output_chain.handle(Turn(answer, "model"))
        if not out.allowed:
            return Reply(REFUSAL, out.action, decision, out)
        return Reply(out.turn.text, Action.ALLOW, decision, out)
