"""Tests for part 8: Template Method. Run with `python -m pytest -q`."""
import pytest

from template_method import before
from template_method.classic import Experiment, FloatOrSink, ShadowClock, VinegarVolcano, morning
from template_method.composed import Judge, ScoredEval, evaluate, exact, fields, key_points, order_parse, order_prompt, qa_prompt
from template_method.demo import (
    FAIL_ON,
    JUDGE_SCRIPT,
    ORDER_CASES,
    QA_CASES,
    SCRIPT,
    SUMMARY_CASES,
    evals,
    make_model,
    run,
)
from template_method.evals import ExactMatchQA, JsonExtraction, SummaryCoverage, normalise
from template_method.harness import SEED, SYSTEM, CaseResult, EvalHarness, Report, Score, Unparseable
from template_method.models import Case, FakeModel, ModelError


class Spy(EvalHarness):
    """Records every step the template calls, in order. Scores 1 if the reply says 'yes'."""

    name = "spy"

    def __init__(self):
        self.calls = []

    def before_run(self, cases):
        self.calls.append(("before_run", len(cases)))

    def render(self, case):
        self.calls.append(("render", case.id))
        return case.input

    def parse(self, raw):
        self.calls.append(("parse", raw))
        if raw == "???":
            raise Unparseable("no idea")
        return raw

    def score(self, answer, case):
        self.calls.append(("score", case.id))
        return Score(1.0 if answer == "yes" else 0.0)

    def passes(self, score, case):
        self.calls.append(("passes", case.id))
        return super().passes(score, case)

    def on_result(self, result):
        self.calls.append(("on_result", result.case_id))

    def aggregate(self, results):
        self.calls.append(("aggregate", len(results)))
        return super().aggregate(results)

    def after_run(self, report):
        self.calls.append(("after_run", report.total))


SPY_CASES = [Case("a", "say yes", None), Case("b", "say no", None), Case("c", "time out", None), Case("d", "mumble", None)]


def spy_model():
    return FakeModel({"say yes": "yes", "say no": "no", "mumble": "???"}, fail_on=("time out",))


# ---------------------------------------------------------------- the classic GoF version

def test_classic_every_experiment_goes_in_the_same_order():
    for exp in morning():
        log = exp.run()
        kinds = [line.split(":")[0] for line in log]
        assert kinds[0] == "Question" and kinds[1] == "Guess first" and kinds[-1] == "Tidy up"
        assert kinds.index("Watch") < kinds.index("Why") < kinds.index("Tidy up")
        assert all(k == "Set up" for k in kinds[kinds.index("Set up"):kinds.index("Watch")])


def test_classic_hook_attribute_adds_a_step_at_the_right_moment():
    log = VinegarVolcano().run()
    goggles = log.index("Grown-up: goggles on, and stand back")
    assert goggles == 2 and log[goggles + 1].startswith("Set up")
    assert not any(line.startswith("Grown-up") for line in FloatOrSink().run())


def test_classic_hooks_have_defaults_and_can_be_changed():
    assert ShadowClock().run()[1] == "Guess first: no idea yet, which is a fine guess"
    assert FloatOrSink().run()[1] == "Guess first: both float, oranges are round"
    assert VinegarVolcano().run()[-1] == "Tidy up: tray in the sink, and the floor, and the cat"
    assert ShadowClock().run()[-1] == "Tidy up: everything back in the box"


def test_classic_an_experiment_must_fill_in_the_primitive_steps():
    with pytest.raises(TypeError):
        Experiment()

    class HalfDone(Experiment):
        def question(self):
            return "?"

    with pytest.raises(TypeError):
        HalfDone()


# ---------------------------------------------------------------- one contract for every eval

@pytest.mark.parametrize("harness, cases", evals(), ids=lambda x: getattr(x, "name", ""))
def test_contract_every_case_is_in_the_report_once_in_order(harness, cases):
    report = harness.run(make_model(), cases)
    assert [r.case_id for r in report.results] == [c.id for c in cases]
    assert report.total == len(cases)


@pytest.mark.parametrize("harness, cases", evals(), ids=lambda x: getattr(x, "name", ""))
def test_contract_one_call_per_case_with_the_fixed_settings(harness, cases):
    model = make_model()
    harness.run(model, cases)
    assert len(model.calls) == len(cases)
    assert {(c.system, c.temperature, c.seed) for c in model.calls} == {(SYSTEM, 0.0, SEED)}


@pytest.mark.parametrize("harness, cases", evals(), ids=lambda x: getattr(x, "name", ""))
def test_contract_scores_are_between_0_and_1_and_pass_means_threshold(harness, cases):
    for r in harness.run(make_model(), cases).results:
        assert 0.0 <= r.score <= 1.0
        assert r.passed == (r.error is None and r.score >= harness.threshold)


@pytest.mark.parametrize("harness, cases", evals(), ids=lambda x: getattr(x, "name", ""))
def test_contract_two_runs_give_the_same_report(harness, cases):
    model = make_model()
    assert harness.run(model, cases) == harness.run(model, cases)


@pytest.mark.parametrize("harness, cases", evals(), ids=lambda x: getattr(x, "name", ""))
def test_contract_mean_counts_every_case(harness, cases):
    report = harness.run(make_model(), cases)
    assert report.metrics["mean"] == pytest.approx(sum(r.score for r in report.results) / len(cases))
    assert report.metrics["pass_rate"] == pytest.approx(report.passed / len(cases))


# ---------------------------------------------------------------- the skeleton's own rules

def test_skeleton_calls_the_steps_in_order():
    spy = Spy()
    spy.run(spy_model(), SPY_CASES[:1])
    assert spy.calls == [("before_run", 1), ("render", "a"), ("parse", "yes"), ("score", "a"), ("passes", "a"),
                         ("on_result", "a"), ("aggregate", 1), ("after_run", 1)]


def test_skeleton_a_failed_call_is_a_failed_case_and_skips_parse_and_score():
    spy = Spy()
    report = spy.run(spy_model(), [SPY_CASES[2]])
    (r,) = report.results
    assert r.error.startswith("ModelError") and r.score == 0.0 and not r.passed and r.raw is None
    assert [c[0] for c in spy.calls] == ["before_run", "render", "on_result", "aggregate", "after_run"]
    assert report.errors == 1 and report.metrics["mean"] == 0.0


def test_skeleton_an_unparseable_reply_fails_but_is_not_an_error():
    spy = Spy()
    (r,) = spy.run(spy_model(), [SPY_CASES[3]]).results
    assert r.error is None and not r.passed and r.score == 0.0 and r.raw == "???"
    assert r.why == "unparseable: no idea"
    assert ("score", "d") not in spy.calls


def test_skeleton_on_result_sees_every_case_errors_included():
    spy = Spy()
    spy.run(spy_model(), SPY_CASES)
    assert [c[1] for c in spy.calls if c[0] == "on_result"] == ["a", "b", "c", "d"]


def test_skeleton_mixed_run_counts():
    report = Spy().run(spy_model(), SPY_CASES)
    assert (report.total, report.passed, report.errors) == (4, 1, 1)
    assert report.metrics == {"mean": 0.25, "pass_rate": 0.25}
    assert "spy: 1/4 passed, 1 errors" in report.summary()


def test_skeleton_run_cannot_be_overridden():
    with pytest.raises(TypeError, match="overrides run"):
        class Cheat(Spy):
            def run(self, model, cases):
                return Report("cheat", (), {"mean": 1.0})


def test_skeleton_run_case_cannot_be_overridden_either():
    with pytest.raises(TypeError, match="overrides run_case"):
        class Cheat(Spy):
            def run_case(self, model, case):
                return None


def test_skeleton_a_score_outside_0_to_1_is_a_bug_and_says_so():
    class Percent(Spy):
        def score(self, answer, case):
            return Score(100.0)

    with pytest.raises(ValueError, match="scores run from 0 to 1"):
        Percent().run(spy_model(), SPY_CASES[:1])


def test_skeleton_case_ids_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        Spy().run(spy_model(), [SPY_CASES[0], SPY_CASES[0]])


def test_skeleton_an_empty_run_is_a_report_not_a_crash():
    report = Spy().run(spy_model(), [])
    assert report.total == 0 and report.metrics == {"mean": 0.0, "pass_rate": 0.0}


def test_skeleton_cases_can_be_any_iterable():
    report = Spy().run(spy_model(), (c for c in SPY_CASES[:2]))
    assert report.total == 2


def test_harness_is_abstract_until_render_and_score_exist():
    with pytest.raises(TypeError):
        EvalHarness()

    class NoScore(EvalHarness):
        def render(self, case):
            return ""

    with pytest.raises(TypeError):
        NoScore()


def test_hook_passes_can_change_the_rule_per_case():
    class Lenient(SummaryCoverage):
        def passes(self, score, case):
            return score >= (0.3 if "custom" in case.input else self.threshold)

    report = Lenient().run(make_model(), SUMMARY_CASES)
    assert [r.passed for r in report.results] == [True, True, True]


def test_hook_aggregate_includes_the_parts_of_a_score():
    report = SummaryCoverage().run(make_model(), SUMMARY_CASES)
    assert set(report.metrics) == {"mean", "pass_rate", "brevity", "coverage"}
    assert report.metrics["coverage"] == 1.0


def test_hook_after_run_can_collect_reports_without_touching_the_skeleton():
    class Collected(ExactMatchQA):
        seen = []

        def after_run(self, report):
            self.seen.append(report.summary())

    Collected().run(make_model(), QA_CASES)
    assert Collected.seen == ["qa-exact: 3/5 passed, 1 errors (mean 0.60, pass_rate 0.60)"]


# ---------------------------------------------------------------- the three evals

@pytest.mark.parametrize("raw, want", [
    ("PLA.", "pla"), ("The 0.4 mm", "0.4 mm"), ("  No!  ", "no"), ("A gear, cube.", "gear cube"), ("3.5", "3.5"),
])
def test_normalise(raw, want):
    assert normalise(raw) == want


def test_qa_results_case_by_case():
    report = ExactMatchQA().run(make_model(), QA_CASES)
    assert [(r.case_id, r.passed) for r in report.results] == [
        ("qa-1", True), ("qa-2", True), ("qa-3", False), ("qa-4", False), ("qa-5", True)]
    assert report.results[3].error == "ModelError: timed out after 30s (days do I have to return)"


def test_qa_accepts_any_of_several_answers():
    model = FakeModel({"nozzle": "0.4mm"})
    assert ExactMatchQA().run(model, [QA_CASES[1]]).passed == 1


def test_qa_exact_match_is_harsh_on_a_right_answer_in_other_words():
    r = ExactMatchQA().run(make_model(), QA_CASES).results[2]
    assert r.answer == "not yet india only for now" and r.score == 0.0


@pytest.mark.parametrize("raw, want", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('```\n{"a": 1}\n```', {"a": 1}),
    ('Sure! Here it is: {"a": 1} Anything else?', {"a": 1}),
])
def test_json_parse_finds_the_object(raw, want):
    assert JsonExtraction().parse(raw) == want


@pytest.mark.parametrize("raw, why", [
    ('{"order_id": "LBL-1052", "quan', "no complete JSON object"),
    ("I can't help with that.", "no complete JSON object"),
    ('{"a": 1,}', "bad JSON"),
])
def test_json_parse_says_why_it_cannot(raw, why):
    with pytest.raises(Unparseable, match=why):
        JsonExtraction().parse(raw)


def test_json_scores_field_by_field_and_types_count():
    report = JsonExtraction().run(make_model(), ORDER_CASES)
    assert [r.score for r in report.results] == pytest.approx([1.0, 2 / 3, 0.0, 1.0])
    assert report.results[1].why == "quantity: got '1', want 1"
    assert report.results[2].why == "unparseable: no complete JSON object in the reply"


def test_summary_coverage_and_brevity():
    report = SummaryCoverage().run(make_model(), SUMMARY_CASES)
    assert [r.passed for r in report.results] == [True, True, False]
    long = report.results[2]
    assert long.parts == {"coverage": 1.0, "brevity": pytest.approx(0.32)}
    assert long.why == "4/4 key points, 42 words"


def test_summary_missing_points_are_named():
    model = FakeModel({"chewed": "Someone asks about PLA."})
    (r,) = SummaryCoverage().run(model, [SUMMARY_CASES[1]]).results
    assert r.score == 0.25 and r.why == "1/4 key points, missing chew, safe, four"


# ---------------------------------------------------------------- characterisation: the bugs in before.py

def test_bug1_before_drops_failed_calls_and_the_score_goes_up():
    assert before.eval_qa(make_model(), QA_CASES) == 0.75
    assert ExactMatchQA().run(make_model(), QA_CASES).metrics["mean"] == 0.6


def test_bug1_before_and_after_agree_when_nothing_fails():
    healthy = FakeModel(SCRIPT)  # no fail_on: the return question gets the default answer, and fails
    assert before.eval_qa(healthy, QA_CASES) == ExactMatchQA().run(healthy, QA_CASES).metrics["mean"]


def test_bug2_before_summary_runs_hot_and_moves_between_runs():
    model = make_model()
    scores = {round(before.eval_summary(model, SUMMARY_CASES), 4) for _ in range(6)}
    assert len(scores) > 1
    assert {c.temperature for c in model.calls} == {0.7} and {c.seed for c in model.calls} == {None}


def test_bug2_the_harness_summary_does_not_move():
    model = make_model()
    scores = {SummaryCoverage().run(model, SUMMARY_CASES).metrics["mean"] for _ in range(6)}
    assert len(scores) == 1


def test_bug2_a_seed_alone_makes_a_hot_run_repeatable_but_not_the_number_you_ship():
    model = make_model()
    prompt = SummaryCoverage().render(SUMMARY_CASES[0])
    replies = {model.complete(prompt, temperature=0.7, seed=99) for _ in range(5)}
    assert len(replies) == 1


def test_bug3_before_json_counts_every_run_so_far():
    before.RESULTS.clear()
    model = make_model()
    assert before.eval_json(model, ORDER_CASES)[1] == 4
    assert before.eval_json(model, ORDER_CASES)[1] == 8
    before.RESULTS.clear()


def test_bug3_the_harness_starts_every_run_empty():
    model, h = make_model(), JsonExtraction()
    assert h.run(model, ORDER_CASES).total == h.run(model, ORDER_CASES).total == 4


# ---------------------------------------------------------------- composed: the scoring as strategies

def test_composed_exact_scores_match_the_subclass():
    sub = ExactMatchQA().run(make_model(), QA_CASES)
    comp = evaluate(make_model(), QA_CASES, render=qa_prompt, scorers={"exact": exact})
    assert [r.score for r in comp.results] == [r.score for r in sub.results]
    assert [r.passed for r in comp.results] == [r.passed for r in sub.results]


def test_composed_fields_scores_match_the_subclass():
    sub = JsonExtraction().run(make_model(), ORDER_CASES)
    comp = evaluate(make_model(), ORDER_CASES, render=order_prompt, parse=order_parse, scorers={"fields": fields})
    assert [r.score for r in comp.results] == pytest.approx([r.score for r in sub.results])


def test_composed_key_points_without_the_length_rule():
    comp = evaluate(make_model(), SUMMARY_CASES, render=SummaryCoverage().render, scorers={"points": key_points},
                    threshold=0.75)
    assert [r.passed for r in comp.results] == [True, True, True]


def test_composed_two_scorers_first_decides_both_reported():
    judge = Judge(FakeModel(JUDGE_SCRIPT, default="1"))
    report = evaluate(make_model(), QA_CASES, render=qa_prompt, scorers={"exact": exact, "judge": judge})
    assert report.metrics["score:exact"] == pytest.approx(0.6)
    assert report.metrics["score:judge"] == pytest.approx(0.75)
    qa3 = report.results[2]
    assert not qa3.passed and qa3.parts == {"score:exact": 0.0, "score:judge": 0.75}


def test_composed_judge_first_flips_the_pass_on_a_paraphrase():
    judge = Judge(FakeModel(JUDGE_SCRIPT, default="1"))
    report = evaluate(make_model(), QA_CASES, render=qa_prompt, scorers={"judge": judge, "exact": exact},
                      threshold=0.75)
    assert report.results[2].passed


def test_composed_skeleton_rules_still_hold():
    report = evaluate(make_model(), QA_CASES, render=qa_prompt, scorers={"exact": exact})
    assert report.errors == 1 and report.total == 5


def test_judge_uses_fixed_settings_and_handles_a_garbled_mark():
    jm = FakeModel({"Answer to mark: PLA": "Five stars!"})
    s = Judge(jm)("PLA", QA_CASES[0])
    assert s.value == 0.0 and "no mark" in s.why
    assert jm.calls[0].temperature == 0.0 and jm.calls[0].seed == SEED


@pytest.mark.parametrize("mark, value", [("1", 0.0), ("3", 0.5), ("5", 1.0), ("I'd say 4", 0.75)])
def test_judge_maps_marks_to_0_to_1(mark, value):
    assert Judge(FakeModel({"Answer": mark}))("x", QA_CASES[0]).value == value


def test_scored_eval_needs_a_scorer():
    with pytest.raises(ValueError):
        ScoredEval("empty", qa_prompt, {})


def test_scored_eval_is_still_an_eval_harness():
    assert isinstance(ScoredEval("x", qa_prompt, {"exact": exact}), EvalHarness)


# ---------------------------------------------------------------- the model and the demo

def test_fake_model_fails_on_request_and_records_the_call():
    m = FakeModel({}, fail_on=("boom",))
    with pytest.raises(ModelError):
        m.complete("boom", system="s", temperature=0.0, seed=1)
    assert m.calls[0].system == "s"


def test_fake_model_is_steady_when_cold():
    m = make_model()
    prompt = SummaryCoverage().render(SUMMARY_CASES[0])
    assert {m.complete(prompt) for _ in range(20)} == {SCRIPT["LBL-1042"][0]}


def test_demo_runs_end_to_end():
    out = run()
    assert "qa-exact: 3/5 passed, 1 errors" in out
    assert "order-json: 2/4 passed, 0 errors" in out
    assert "summary-coverage: 2/3 passed" in out
    assert "json 0.67 over 8 cases" in out
    assert "score:judge 0.75" in out
    assert FAIL_ON[0] in out
