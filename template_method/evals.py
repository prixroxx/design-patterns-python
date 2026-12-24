"""Three evals, three small subclasses. Each fills in the steps that differ and nothing else.

    ExactMatchQA     short factual answers: normalise both sides, then they match or they don't
    JsonExtraction   pull an order out of a message as JSON: parse it (fences and all), score field by field
    SummaryCoverage  one-line summaries for the support team: did it keep the key points, and is it short?
"""
from __future__ import annotations

import json
import re
import string
from typing import Any

from .harness import EvalHarness, Score, Unparseable
from .models import Case


def normalise(text: str) -> str:
    """Lower case, no punctuation, no articles, single spaces: "The 0.4 mm." and "0.4 mm" match."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation.replace(".", "")))
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


class ExactMatchQA(EvalHarness):
    name = "qa-exact"

    def render(self, case: Case) -> str:
        return f"Question: {case.input}\nAnswer with just the answer, no explanation."

    def parse(self, raw: str) -> str:
        return normalise(raw)

    def score(self, answer: str, case: Case) -> Score:
        accepted = case.expected if isinstance(case.expected, tuple) else (case.expected,)
        if answer in {normalise(a) for a in accepted}:
            return Score(1.0, "matches")
        return Score(0.0, f"got {answer!r}")


class JsonExtraction(EvalHarness):
    name = "order-json"
    fields = ("order_id", "item", "quantity")

    def render(self, case: Case) -> str:
        return ("Extract the order from this message as JSON with the keys order_id, item and quantity "
                f"(a number). Reply with the JSON only.\n\nMessage: {case.input}")

    def parse(self, raw: str) -> dict:
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        if fence:
            text = fence.group(1)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise Unparseable("no complete JSON object in the reply")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as e:
            raise Unparseable(f"bad JSON: {e.msg}") from None
        if not isinstance(data, dict):
            raise Unparseable("the JSON isn't an object")
        return data

    def score(self, answer: dict, case: Case) -> Score:
        wrong = [f"{k}: got {answer.get(k)!r}, want {case.expected[k]!r}"
                 for k in self.fields if answer.get(k) != case.expected[k]]
        return Score((len(self.fields) - len(wrong)) / len(self.fields), "; ".join(wrong) or "all fields right")


class SummaryCoverage(EvalHarness):
    name = "summary-coverage"
    threshold = 0.75
    max_words = 25

    def render(self, case: Case) -> str:
        return f"Summarise this customer message in one sentence for the support team.\n\nMessage: {case.input}"

    def score(self, answer: str, case: Case) -> Score:
        low = answer.lower()
        # each key point is a tuple of words that count as saying it: ("late", "delayed")
        kept = [any(w.lower() in low for w in point) for point in case.expected]
        coverage = sum(kept) / len(kept)
        words = len(answer.split())
        brevity = 1.0 if words <= self.max_words else max(0.0, 1 - (words - self.max_words) / self.max_words)
        missing = [point[0] for point, k in zip(case.expected, kept) if not k]
        why = f"{sum(kept)}/{len(kept)} key points" + (f", missing {', '.join(missing)}" if missing else "")
        if brevity < 1:
            why += f", {words} words"
        return Score(round(coverage * brevity, 4), why, {"coverage": coverage, "brevity": brevity})
