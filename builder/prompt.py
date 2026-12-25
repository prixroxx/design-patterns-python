"""A second builder, for the prompt itself: sections in, a prompt that fits a token budget out.

A retrieval prompt has parts that must be there (who the assistant is, its rules, the question)
and parts that are nice to have (more sources, more worked examples). Callers add sections in
whatever order suits them. build() puts them in the right order, measures the result, and if
it's over budget, drops the nice-to-haves in a fixed order until it fits:

  1. worked examples after the first, newest first
  2. sources, lowest score first, keeping at least `keep_sources`
  3. the first worked example
  4. and if it still doesn't fit, PromptTooLong, saying what's in it

Sources are numbered after trimming, so [1] in the reply always means a source the model saw.
Every drop is written to `Prompt.log`, because "why did the bot not use the returns policy?" is
a question someone will ask, and "it was trimmed to fit 600 tokens" is a good answer to have.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .provider import estimate_tokens
from .request import Message


class PromptTooLong(ValueError):
    pass


@dataclass(frozen=True)
class Source:
    ref: str
    text: str
    score: float


@dataclass(frozen=True)
class Prompt:
    system: str
    messages: tuple[Message, ...]
    tokens: int
    budget: int | None
    sources: tuple[Source, ...]  # the ones kept, in the order numbered
    examples: int  # how many worked examples were kept
    dropped: tuple[str, ...] = ()  # what was trimmed, in the order it went
    log: tuple[tuple[str, int], ...] = ()  # (what happened, tokens after)


def count(system: str, messages) -> int:
    """The prompt's size, counted the way the provider counts it (provider.payload_tokens)."""
    return estimate_tokens(system) + sum(estimate_tokens(m.content) + 3 for m in messages)


@dataclass
class PromptBuilder:
    budget_tokens: int | None = None
    keep_sources: int = 1
    _role: str = ""
    _rules: list[str] = field(default_factory=list)
    _sources: list[Source] = field(default_factory=list)
    _examples: list[tuple[str, str]] = field(default_factory=list)
    _question: str = ""

    def role(self, text: str) -> PromptBuilder:
        self._role = text.strip()
        return self

    def rule(self, text: str) -> PromptBuilder:
        self._rules.append(text.strip())
        return self

    def source(self, ref: str, text: str, score: float = 1.0) -> PromptBuilder:
        self._sources.append(Source(ref, text.strip(), score))
        return self

    def example(self, question: str, answer: str) -> PromptBuilder:
        """A worked example: a question and the answer you'd like, sent as a user turn and an assistant turn."""
        self._examples.append((question.strip(), answer.strip()))
        return self

    def question(self, text: str) -> PromptBuilder:
        self._question = text.strip()
        return self

    def budget(self, tokens: int) -> PromptBuilder:
        if tokens < 1:
            raise ValueError("budget: must be at least 1 token")
        self.budget_tokens = tokens
        return self

    # ------------------------------------------------------------ assembling

    def _render(self, sources: list[Source], examples: list[tuple[str, str]]) -> tuple[str, tuple[Message, ...]]:
        system = self._role
        if self._rules:
            system += "\n\nRules:\n" + "\n".join(f"- {r}" for r in self._rules)
        msgs: list[Message] = []
        for q, a in examples:
            msgs += [Message("user", q), Message("assistant", a)]
        body = ""
        if sources:
            body = "Sources:\n" + "\n".join(f"[{i}] ({s.ref}) {s.text}" for i, s in enumerate(sources, 1)) + "\n\n"
        msgs.append(Message("user", body + f"Question: {self._question}"))
        return system, tuple(msgs)

    def build(self) -> Prompt:
        missing = [n for n, v in (("role", self._role), ("question", self._question)) if not v]
        if missing:
            raise ValueError(f"prompt: {' and '.join(missing)} not set")
        sources = sorted(self._sources, key=lambda s: -s.score)
        examples = list(self._examples)
        system, msgs = self._render(sources, examples)
        size = count(system, msgs)
        log = [(f"all sections: {len(sources)} sources, {len(examples)} examples", size)]
        dropped: list[str] = []
        budget = self.budget_tokens

        def drop(what: str) -> int:
            nonlocal system, msgs
            system, msgs = self._render(sources, examples)
            dropped.append(what)
            n = count(system, msgs)
            log.append((f"dropped {what}", n))
            return n

        if budget is not None:
            while size > budget and len(examples) > 1:
                q, _ = examples.pop()
                size = drop(f"example {q!r}")
            while size > budget and len(sources) > self.keep_sources:
                s = sources.pop()
                size = drop(f"source {s.ref} (score {s.score:.2f})")
            while size > budget and examples:
                q, _ = examples.pop()
                size = drop(f"example {q!r}")
            if size > budget:
                raise PromptTooLong(f"prompt: {size} tokens with only the required sections and "
                                    f"{len(sources)} source(s); the budget is {budget}")
            log.append((f"fits: {size} of {budget}", size))
        return Prompt(system, msgs, size, budget, tuple(sources), len(examples), tuple(dropped), tuple(log))
