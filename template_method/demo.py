"""An end-to-end run: three evals for the Layer by Layer support bot, on one scripted model.

    python -m template_method.demo

Then the three old scripts from before.py on the same data, twice each, and then the QA set again
with the scoring passed in: exact match and a judge model side by side.
"""
from __future__ import annotations

from . import before
from .composed import Judge, evaluate, exact, qa_prompt
from .evals import ExactMatchQA, JsonExtraction, SummaryCoverage
from .harness import Report
from .models import Case, FakeModel

QA_CASES = [
    Case("qa-1", "What material are the puzzle pieces printed in?", "PLA"),
    Case("qa-2", "Which nozzle size do you print the gear toys with?", ("0.4 mm", "0.4mm")),
    Case("qa-3", "Do you ship outside India?", "no"),
    Case("qa-4", "How many days do I have to return a toy?", "14"),
    Case("qa-5", "Are the toys safe for children under three?", "no"),
]

ORDER_CASES = [
    Case("order-1", "Hi, I'd like 2 of the gear cubes for order LBL-1050.",
         {"order_id": "LBL-1050", "item": "gear cube", "quantity": 2}),
    Case("order-2", "Order LBL-1051: one marble run, please.",
         {"order_id": "LBL-1051", "item": "marble run", "quantity": 1}),
    Case("order-3", "Can you add three shadow puzzles to LBL-1052?",
         {"order_id": "LBL-1052", "item": "shadow puzzle", "quantity": 3}),
    Case("order-4", "LBL-1053, a single periodic table set.",
         {"order_id": "LBL-1053", "item": "periodic table set", "quantity": 1}),
]

SUMMARY_CASES = [
    Case("sum-1", "Hello, my order LBL-1042 was meant to come last Friday and it still isn't here. When it "
                  "finally does, I'd like a replacement for the gear that arrived cracked in my last order too.",
         (("late", "delayed", "isn't here"), ("cracked", "broken"), ("LBL-1042",))),
    Case("sum-2", "My son chewed one of the marble run pieces. Is PLA safe? He's four. He seems fine but I'm worried.",
         (("chew",), ("PLA",), ("safe",), ("four", "son", "child"))),
    Case("sum-3", "Do you do custom prints? I want a model of our dog, Biscuit, about 10 cm tall, in brown, for "
                  "my dad's birthday on the 3rd.",
         (("custom",), ("dog",), ("birthday",), ("10 cm",))),
]

SCRIPT = {
    # questions
    "puzzle pieces printed in": "PLA.",
    "nozzle size": "0.4 mm",
    "ship outside India": "Not yet, India only for now.",
    "children under three": "No.",
    # orders
    "LBL-1050": '```json\n{"order_id": "LBL-1050", "item": "gear cube", "quantity": 2}\n```',
    "LBL-1051": '{"order_id": "LBL-1051", "item": "marble run", "quantity": "1"}',
    "LBL-1052": '{"order_id": "LBL-1052", "item": "shadow puzzle", "quan',
    "LBL-1053": 'Sure! {"order_id": "LBL-1053", "item": "periodic table set", "quantity": 1}',
    # summaries: (what it says at temperature 0, what it sometimes says when it runs hot)
    "LBL-1042": ("LBL-1042 is late, and they want a replacement for a gear that arrived cracked.",
                 "A customer is unhappy about an order."),
    "chewed": ("A parent asks if PLA is safe after their four-year-old chewed a marble run piece.",
               "A parent has a question about one of the marble runs."),
    "custom prints": ("The customer would like to know whether the shop offers custom prints, because they are "
                      "hoping to get a brown model of their dog Biscuit, roughly 10 cm tall, made in time for "
                      "their dad's birthday on the 3rd of the month."),
}

FAIL_ON = ("days do I have to return",)

JUDGE_SCRIPT = {"Answer to mark: PLA": "5", "Answer to mark: 0.4 mm": "5",
                "Answer to mark: Not yet, India only": "4", "Answer to mark: No.": "5"}


def make_model() -> FakeModel:
    return FakeModel(SCRIPT, fail_on=FAIL_ON)


def evals():
    return [(ExactMatchQA(), QA_CASES), (JsonExtraction(), ORDER_CASES), (SummaryCoverage(), SUMMARY_CASES)]


def report_lines(report: Report) -> list[str]:
    lines = [report.summary()]
    for r in report.results:
        mark = "pass" if r.passed else ("ERROR" if r.error else "fail")
        lines.append(f"  {r.case_id:8} {mark:5} {r.score:.2f}  {r.error or r.why}")
    return lines


def run() -> str:
    model = make_model()
    lines = ["Template Method: one harness, three evals", ""]
    for harness, cases in evals():
        lines += report_lines(harness.run(model, cases)) + [""]
    calls = {(c.temperature, c.seed, c.system[:20]) for c in model.calls}
    lines.append(f"{len(model.calls)} model calls, all with the same settings: {sorted(calls)}")
    lines += ["", "The old scripts from before.py, same data, run twice each:"]
    old = make_model()
    before.RESULTS.clear()
    for i in (1, 2):
        mean, count = before.eval_json(old, ORDER_CASES)
        lines.append(f"  run {i}: qa {before.eval_qa(old, QA_CASES):.2f}   "
                     f"summary {before.eval_summary(old, SUMMARY_CASES):.2f}   json {mean:.2f} over {count} cases")
    lines += ["", "The QA set again, scored two ways at once (composed.py):"]
    report = evaluate(make_model(), QA_CASES, render=qa_prompt, name="qa-two-ways",
                      scorers={"exact": exact, "judge": Judge(FakeModel(JUDGE_SCRIPT, default="1"))})
    lines += report_lines(report)
    return "\n".join(lines)


if __name__ == "__main__":
    print(run())
