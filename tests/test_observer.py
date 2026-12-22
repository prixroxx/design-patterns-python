"""Tests for part 2: Observer. Run with `python -m pytest -q`."""
import asyncio
import gc
import io
import json

import pytest

from observer import before
from observer.agent import Agent, CancelToken, ModelReply, ScriptedModel
from observer.bridge import AsyncBridge
from observer.bus import EventBus
from observer.classic import FilamentCounter, PhoneAlert, PrintJob, ProgressBar, Subject
from observer.demo import PRICES, TASK, TOOLS, run_once, script
from observer.events import (
    END_OF_RUN,
    CostUpdated,
    Event,
    ModelUsage,
    RunCancelled,
    RunFailed,
    RunFinished,
    RunStarted,
    StepStarted,
    TokenStreamed,
    ToolCalled,
    ToolReturned,
)
from observer.observers import BudgetGuard, ConsoleStream, CostMeter, JsonlTrace, Recorder


def agent(bus=None, replies=None, **kw):
    return Agent(ScriptedModel(replies or script(), **kw), TOOLS, bus)


def lifecycle(events):
    return [e.kind for e in events if not isinstance(e, TokenStreamed)]


# ---------------------------------------------------------------- the classic GoF version


def test_classic_observers_each_pull_what_they_need():
    job = PrintJob("shadow puzzle", layers=4)
    bar, alert, filament = ProgressBar(width=8), PhoneAlert(), FilamentCounter(grams_per_layer=1.5)
    for o in (bar, alert, filament):
        job.attach(o)
    for _ in range(4):
        job.print_layer()
    assert bar.frames == ["[##......] 1/4", "[####....] 2/4", "[######..] 3/4", "[########] 4/4"]
    assert alert.sent == ["shadow puzzle: done"]
    assert filament.used == 6.0


def test_classic_an_observer_can_detach_itself_mid_notify_without_skipping_the_next_one():
    job = PrintJob("benchy", layers=1)
    alert, bar = PhoneAlert(), ProgressBar(width=4)
    job.attach(alert)  # alert detaches itself during this notify...
    job.attach(bar)  # ...and bar, next in the list, must still hear about it
    job.print_layer()
    assert alert.sent == ["benchy: done"]
    assert bar.frames == ["[####] 1/1"]
    job.fail("spaghetti")
    assert alert.sent == ["benchy: done"]  # detached, so it heard nothing more


def test_classic_without_the_copy_the_next_observer_is_skipped():
    """Why Subject.notify() loops over list(self._observers): remove that and this happens."""

    class NaiveJob(PrintJob):
        def notify(self):
            for o in self._observers:  # no copy
                o.update(self)

    job = NaiveJob("benchy", layers=1)
    alert, bar = PhoneAlert(), ProgressBar(width=4)
    job.attach(alert)
    job.attach(bar)
    job.print_layer()
    assert alert.sent == ["benchy: done"]
    assert bar.frames == []  # skipped: the list shifted under the loop


def test_classic_attach_is_idempotent():
    s, bar = Subject(), ProgressBar()
    s.attach(bar)
    s.attach(bar)
    assert len(s._observers) == 1


# ---------------------------------------------------------------- the bus


def test_observers_only_get_the_types_they_asked_for():
    bus = EventBus()
    usage, everything = Recorder(), Recorder()
    bus.subscribe(usage, to=ModelUsage)
    bus.subscribe(everything)  # default: Event, which every event is
    agent(bus).run(TASK, run_id="r")
    assert {e.kind for e in usage.events} == {"ModelUsage"}
    assert len(usage.events) == 3
    assert len(everything.events) > len(usage.events)


def test_subscribe_to_several_types_at_once():
    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec, to=(ToolCalled, ToolReturned))
    agent(bus).run(TASK)
    assert rec.kinds == ["ToolCalled", "ToolReturned"] * 2


def test_cancelled_subscription_hears_nothing_more():
    bus, rec = EventBus(), Recorder()
    sub = bus.subscribe(rec)
    bus.publish(StepStarted("r", step=1))
    sub.cancel()
    sub.cancel()  # twice is fine
    bus.publish(StepStarted("r", step=2))
    assert [e.step for e in rec.events] == [1]
    assert bus.subscriptions == []
    assert "cancelled" in repr(sub)


def test_subscription_as_a_context_manager():
    bus, rec = EventBus(), Recorder()
    with bus.subscribe(rec):
        bus.publish(StepStarted("r", step=1))
    bus.publish(StepStarted("r", step=2))
    assert len(rec.events) == 1


def test_cancelling_another_observer_during_delivery_takes_effect_at_once():
    bus, late = EventBus(), Recorder()
    subs = {}

    def bouncer(event):
        subs["late"].cancel()

    bus.subscribe(bouncer)
    subs["late"] = bus.subscribe(late)
    bus.publish(StepStarted("r", step=1))
    assert late.events == []


def test_subscribing_during_delivery_starts_with_the_next_event():
    bus, newcomer = EventBus(), Recorder()

    def recruiter(event):
        if event.step == 1:
            bus.subscribe(newcomer)

    bus.subscribe(recruiter)
    bus.publish(StepStarted("r", step=1))
    bus.publish(StepStarted("r", step=2))
    assert [e.step for e in newcomer.events] == [2]


def test_one_failing_observer_doesnt_stop_the_others_or_the_agent():
    bus, rec = EventBus(), Recorder()

    def broken(event):
        raise RuntimeError("dashboard is down")

    bus.subscribe(broken)
    bus.subscribe(rec)
    answer = agent(bus).run(TASK)
    assert answer is not None and answer.startswith("The corners lift")
    assert rec.kinds[-1] == "RunFinished"
    assert len(bus.errors) == len(rec.events)  # it failed on every single event
    assert bus.errors[0].observer == "test_one_failing_observer_doesnt_stop_the_others_or_the_agent.<locals>.broken"
    assert isinstance(bus.errors[0].error, RuntimeError)


def test_raise_mode_lets_the_error_through():
    bus = EventBus(errors="raise")
    bus.subscribe(lambda e: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        bus.publish(StepStarted("r", step=1))
    with pytest.raises(ZeroDivisionError):  # the bus isn't left stuck "mid-delivery"
        bus.publish(StepStarted("r", step=2))
    assert bus.errors == []


def test_events_published_by_an_observer_wait_their_turn():
    """A publishes Y while handling X. B, subscribed after A, must still see X before Y."""
    bus, b = EventBus(), Recorder()

    def a(event):
        if isinstance(event, StepStarted):
            bus.publish(CostUpdated(event.run_id, total_usd=1.0))

    bus.subscribe(a)
    bus.subscribe(b)
    bus.publish(StepStarted("r", step=1))
    assert b.kinds == ["StepStarted", "CostUpdated"]


def test_weak_subscription_ends_when_the_observer_is_collected():
    bus = EventBus()
    rec = Recorder()

    class Widget:
        def on_event(self, event):
            rec(event)

    w = Widget()
    sub = bus.subscribe(w.on_event, weak=True)  # a bound method: held with WeakMethod
    bus.publish(StepStarted("r", step=1))
    del w
    gc.collect()
    bus.publish(StepStarted("r", step=2))
    assert [e.step for e in rec.events] == [1]
    assert not sub.active


def test_weak_lambda_dies_at_once_which_is_the_classic_gotcha():
    bus, calls = EventBus(), []
    bus.subscribe(lambda e: calls.append(e), weak=True)  # nothing else holds the lambda
    gc.collect()
    bus.publish(StepStarted("r", step=1))
    assert calls == []


def test_strong_subscription_keeps_its_observer_alive():
    bus, rec = EventBus(), Recorder()

    class Widget:
        def on_event(self, event):
            rec(event)

    bus.subscribe(Widget().on_event)  # nobody else holds the widget, the bus does
    gc.collect()
    bus.publish(StepStarted("r", step=1))
    assert len(rec.events) == 1


@pytest.mark.parametrize("bad", ["not callable", 42])
def test_non_callables_are_rejected(bad):
    with pytest.raises(TypeError):
        EventBus().subscribe(bad)


def test_to_must_be_event_types():
    with pytest.raises(TypeError):
        EventBus().subscribe(print, to=str)


# ---------------------------------------------------------------- the agent, the subject


def test_the_full_event_sequence_of_a_run():
    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec)
    agent(bus).run(TASK)
    assert lifecycle(rec.events) == [
        "RunStarted",
        "StepStarted", "ModelUsage", "ToolCalled", "ToolReturned",
        "StepStarted", "ModelUsage", "ToolCalled", "ToolReturned",
        "StepStarted", "ModelUsage", "RunFinished",
    ]


def test_tokens_add_up_to_the_text_the_model_wrote():
    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec, to=TokenStreamed)
    answer = agent(bus).run(TASK)
    last_step = max(e.step for e in rec.events)
    assert "".join(e.text for e in rec.events if e.step == last_step) == answer


@pytest.mark.parametrize("how", ["no bus", "empty bus", "four observers"])
def test_the_agent_doesnt_care_who_is_listening(how):
    bus = None if how == "no bus" else EventBus()
    if how == "four observers":
        sink = io.StringIO()
        for o in (ConsoleStream(sink), JsonlTrace(sink), Recorder()):
            bus.subscribe(o)
        bus.subscribe(CostMeter(PRICES), to=ModelUsage)
    assert agent(bus).run(TASK).endswith("about 30 g to spare.")


def test_every_run_ends_with_exactly_one_end_event_and_it_comes_last():
    for replies, kw in [(script(), {}), ([ModelReply("hmm", tool="search_guide", args={"query": "x"})] * 3, {"max_steps": 3})]:
        bus, rec = EventBus(), Recorder()
        bus.subscribe(rec)
        Agent(ScriptedModel(replies), TOOLS, bus, **kw).run(TASK)
        ends = [e for e in rec.events if isinstance(e, END_OF_RUN)]
        assert len(ends) == 1 and rec.events[-1] is ends[0]


def test_a_failing_tool_is_reported_and_the_run_goes_on():
    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec, to=ToolReturned)
    replies = [ModelReply("Checking PETG.", tool="spool_left", args={"material": "ABS"}), ModelReply("No ABS on file.")]
    answer = Agent(ScriptedModel(replies), TOOLS, bus).run(TASK)
    assert answer == "No ABS on file."
    assert rec.events[0].ok is False and "KeyError" in rec.events[0].result


def test_unknown_tool_is_reported_too():
    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec, to=ToolReturned)
    Agent(ScriptedModel([ModelReply("x", tool="laser_cutter"), ModelReply("done")]), TOOLS, bus).run(TASK)
    assert rec.events[0].ok is False


def test_max_steps_ends_the_run_with_a_reason():
    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec, to=RunCancelled)
    loop = [ModelReply("again", tool="search_guide", args={"query": "warping"})] * 5
    assert Agent(ScriptedModel(loop), TOOLS, bus, max_steps=2).run(TASK) is None
    assert rec.events[0].reason == "hit max_steps=2" and rec.events[0].steps == 2


def test_a_crashing_model_publishes_run_failed_then_raises():
    class Broken(ScriptedModel):
        def stream(self, messages):
            raise ConnectionError("provider timed out")
            yield  # pragma: no cover

    bus, rec = EventBus(), Recorder()
    bus.subscribe(rec)
    with pytest.raises(ConnectionError):
        Agent(Broken([]), TOOLS, bus).run(TASK)
    assert rec.kinds == ["RunStarted", "StepStarted", "RunFailed"]
    assert "provider timed out" in rec.events[-1].error


def test_an_observer_can_stop_the_run_mid_stream_through_the_token():
    bus, rec, stop = EventBus(), Recorder(), CancelToken()

    def stop_button(event):  # the user presses Stop after the first few words
        stop.cancel("user pressed stop")

    bus.subscribe(stop_button, to=TokenStreamed)
    bus.subscribe(rec)
    assert agent(bus).run(TASK, cancel=stop) is None
    assert rec.kinds == ["RunStarted", "StepStarted", "TokenStreamed", "ModelUsage", "RunCancelled"]
    assert rec.events[-1].reason == "user pressed stop"


def test_a_token_cancelled_before_the_run_means_no_steps():
    bus, rec, stop = EventBus(), Recorder(), CancelToken()
    stop.cancel("never mind")
    bus.subscribe(rec)
    agent(bus).run(TASK, cancel=stop)
    assert rec.kinds == ["RunStarted", "RunCancelled"]


def test_cancel_token_keeps_the_first_reason():
    t = CancelToken()
    t.cancel("first")
    t.cancel("second")
    assert t.cancelled and t.reason == "first"


# ---------------------------------------------------------------- the observers


def test_console_stream_renders_the_run():
    out = io.StringIO()
    bus = EventBus()
    bus.subscribe(ConsoleStream(out))
    agent(bus).run(TASK)
    text = out.getvalue()
    assert text.startswith("> My PLA print's corners lift")
    assert "Let me check the warping section of your guide.\n  -> search_guide(query='warping')\n" in text
    assert "  <- spool_left: 212 g of PLA left\n" in text
    assert text.endswith("about 30 g to spare.\n[done in 3 steps]\n")


def test_jsonl_trace_writes_one_valid_line_per_event_and_skips_tokens():
    fp, bus, rec = io.StringIO(), EventBus(), Recorder()
    bus.subscribe(JsonlTrace(fp))
    bus.subscribe(rec)
    agent(bus).run(TASK)
    rows = [json.loads(line) for line in fp.getvalue().splitlines()]
    assert [r["type"] for r in rows] == lifecycle(rec.events)
    assert rows[0]["task"] == TASK


def test_cost_meter_does_the_sums():
    bus, meter, usage = EventBus(), CostMeter(PRICES), Recorder()
    bus.subscribe(meter, to=ModelUsage)
    bus.subscribe(usage, to=ModelUsage)
    agent(bus).run(TASK, run_id="r")
    p_in, p_out = PRICES["scripted-mini"]
    expected = sum(e.input_tokens * p_in + e.output_tokens * p_out for e in usage.events) / 1e6
    assert meter.total("r") == pytest.approx(expected)
    assert meter.tokens["r"] == 216
    assert meter.total("nope") == 0.0


def test_cost_meter_keeps_runs_apart():
    bus, meter = EventBus(), CostMeter(PRICES)
    bus.subscribe(meter, to=ModelUsage)
    agent(bus).run(TASK, run_id="a")
    agent(bus).run(TASK, run_id="b")
    assert meter.total("a") == pytest.approx(meter.total("b")) and meter.total("a") > 0


def test_cost_meter_publishes_running_totals_when_given_a_bus():
    bus, totals = EventBus(), Recorder()
    bus.subscribe(CostMeter(PRICES, bus=bus), to=ModelUsage)
    bus.subscribe(totals, to=CostUpdated)
    agent(bus).run(TASK)
    values = [e.total_usd for e in totals.events]
    assert len(values) == 3 and values == sorted(values)


def test_budget_guard_stops_the_run_before_the_expensive_answer():
    r = run_once("scripted-large", limit_usd=0.0025, run_id="b")
    assert r["answer"] is None
    tools = [e.tool for e in r["events"] if isinstance(e, ToolCalled)]
    assert tools == ["search_guide"]  # stopped before spool_left, and before step 3
    assert r["events"][-1].reason == "budget $0.0025 exceeded ($0.0028)"
    assert r["ui"].endswith("Now the PLA spool.\n[stopped: budget $0.0025 exceeded ($0.0028)]\n")


def test_budget_guard_doesnt_depend_on_subscription_order():
    """The guard listens for CostUpdated, which the meter publishes, so it can be subscribed first."""
    bus, stop = EventBus(), CancelToken()
    bus.subscribe(BudgetGuard(0.0025, stop), to=CostUpdated)  # before the meter exists
    bus.subscribe(CostMeter(PRICES, bus=bus), to=ModelUsage)
    assert agent(bus, name="scripted-large").run(TASK, cancel=stop) is None
    assert stop.reason.startswith("budget")


def test_a_cheap_model_stays_under_the_same_budget():
    assert run_once("scripted-mini", limit_usd=0.0025)["answer"] is not None


# ---------------------------------------------------------------- characterisation: before vs after


def test_the_new_agent_matches_the_old_loop(tmp_path):
    out = io.StringIO()
    old = before.run_agent(ScriptedModel(script()), TOOLS, TASK, trace_path=tmp_path / "t.jsonl", out=out)
    new = run_once()
    assert old == new["answer"]
    old_rows = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert old_rows[-2]["cost"] == pytest.approx(new["cost"])
    assert [r["tool"] for r in old_rows if r["type"] == "tool"] == ["search_guide", "spool_left"]


def test_the_old_loop_matches_the_budget_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(before, "PRICES", PRICES)
    old = before.run_agent(ScriptedModel(script(), name="scripted-large"), TOOLS, TASK,
                           trace_path=tmp_path / "t.jsonl", budget_usd=0.0025, out=io.StringIO())
    assert old is None and run_once("scripted-large", limit_usd=0.0025)["answer"] is None


def test_the_old_loop_crashes_on_a_failing_tool_and_the_new_one_doesnt(tmp_path):
    """The difference the characterisation tests found: one bad tool call took the whole old
    run down, mid-trace, with no end record. The new agent reports it and carries on."""
    replies = lambda: [ModelReply("Checking.", tool="spool_left", args={"material": "ABS"}), ModelReply("No ABS on file.")]  # noqa: E731
    with pytest.raises(KeyError):
        before.run_agent(ScriptedModel(replies()), TOOLS, TASK, trace_path=tmp_path / "t.jsonl", out=io.StringIO())
    rows = [json.loads(line)["type"] for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert rows == ["start", "llm"]  # no "done", no "failed": the trace just stops
    assert Agent(ScriptedModel(replies()), TOOLS).run(TASK) == "No ABS on file."


def test_the_old_loop_appends_to_yesterdays_trace(tmp_path):
    path = tmp_path / "t.jsonl"
    for _ in range(2):
        before.run_agent(ScriptedModel(script()), TOOLS, TASK, trace_path=path, out=io.StringIO())
    starts = [line for line in path.read_text().splitlines() if '"start"' in line]
    assert len(starts) == 2  # two runs in one file, and nothing in a line says which run it belongs to


# ---------------------------------------------------------------- the async bridge


async def _stream(maxsize, delay):
    loop = asyncio.get_running_loop()
    bus, rec = EventBus(), Recorder()
    bridge = AsyncBridge(loop, maxsize=maxsize)
    bus.subscribe(bridge)
    bus.subscribe(rec)
    job = asyncio.create_task(asyncio.to_thread(agent(bus).run, TASK))
    got = []
    async for event in bridge.events():
        got.append(event)
        await asyncio.sleep(delay)
    answer = await job
    return got, rec.events, bridge, answer


def test_async_bridge_delivers_every_event_in_order_to_a_fast_consumer():
    got, sent, bridge, answer = asyncio.run(_stream(maxsize=1000, delay=0))
    assert [e.kind for e in got] == [e.kind for e in sent]
    assert bridge.dropped == 0
    assert got[-1].answer == answer


def test_async_bridge_drops_tokens_but_never_lifecycle_events_for_a_slow_consumer():
    got, sent, bridge, answer = asyncio.run(_stream(maxsize=3, delay=0.01))
    assert bridge.dropped > 0
    assert lifecycle(got) == lifecycle(sent)  # every event that matters, in order
    assert isinstance(got[-1], RunFinished) and got[-1].answer == answer


def test_event_to_dict_is_json_ready():
    e = ToolCalled("r", step=1, tool="spool_left", args={"material": "PLA"})
    assert json.loads(json.dumps(e.to_dict())) == {"type": "ToolCalled", "run_id": "r", "step": 1, "tool": "spool_left", "args": {"material": "PLA"}}
    assert isinstance(e, Event) and e.kind == "ToolCalled"
    with pytest.raises(Exception):
        e.tool = "other"  # frozen: one observer can't change what the next one sees


def test_run_started_and_failed_events_exist_for_completeness():
    assert RunStarted("r", task="t", model="m").kind == "RunStarted"
    assert RunFailed("r", error="x", steps=0).steps == 0
