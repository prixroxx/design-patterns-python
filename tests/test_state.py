"""Tests for part 9: State. Run with `python -m pytest -q`."""
import json

import pytest

from state import before, table
from state.actions import Finish, FromHistory, Scripted, Think, ToolCall, thinker
from state.agent import AgentRun, Transition
from state.classic import Finished, Idle, Paused, Printer, Printing, print_day
from state.demo import (
    GOAL,
    HALF,
    refund_rules,
    story_late_yes,
    story_late_yes_before,
    story_no_then_yes,
    story_restart,
    story_thinker,
    story_thinker_before,
    story_two_refunds,
    story_two_refunds_before,
    story_yes,
    two_refund_rules,
    world,
)
from state.states import EVENTS, STATES, Acting, Done, IllegalTransition, Planning, State, WaitingForHuman
from state.tools import Permanent, Shop, Toolbox, Transient

LOOKUP = ToolCall("t1", "lookup_order", {"order_id": "LBL-1042"})
REFUND = ToolCall("t2", "refund", {"order_id": "LBL-1042", "amount": 1800})


def make(script=(), **kw):
    shop, tools = world()
    return AgentRun(GOAL, Scripted(list(script)), tools, **kw), shop


def at(name):
    """A run sitting in the named state, built by the run's own events (never by setting .state)."""
    if name == "planning":
        run, shop = make([LOOKUP])
    elif name == "acting":
        run, shop = make([LOOKUP])
        run.step()
    elif name == "waiting":
        run, shop = make([REFUND])
        run.run()
    else:
        run, shop = make([LOOKUP])
        run.cancel("stop")
    assert run.state.name == name
    return run, shop


def fire(run, event):
    action_id = run.waiting_on.id if run.waiting_on else "t2"
    return {"step": lambda: run.step(), "approve": lambda: run.approve(action_id),
            "reject": lambda: run.reject(action_id, "no"), "cancel": lambda: run.cancel("stop"),
            "expire": lambda: run.expire()}[event]()


# ------------------------------------------------------------------ the textbook printer

def test_classic_print_day_goes_through_every_state_in_order():
    log = print_day()
    moves = [line.strip() for line in log if "->" in line]
    assert moves == ["idle -> heating", "heating -> printing", "printing -> paused", "paused -> printing", "printing -> finished"]


def test_classic_the_same_button_means_different_things():
    p = Printer()
    p.press_start()
    assert p.state.name == "heating"
    p.press_start()
    assert p.state.name == "heating" and p.log[-1] == "[heating] press_start: ignored"


def test_classic_filament_out_only_pauses_a_printing_printer():
    p = Printer()
    p.filament_out()
    assert isinstance(p.state, Idle)
    p.press_start(), p.hot_enough(), p.filament_out()
    assert isinstance(p.state, Paused)


def test_classic_cancel_from_paused_goes_back_to_idle():
    p = Printer()
    p.press_start(), p.hot_enough(), p.filament_out(), p.press_cancel()
    assert isinstance(p.state, Idle)


def test_classic_layers_count_and_finish():
    p = Printer(layers=2)
    p.press_start(), p.hot_enough(), p.layer_done()
    assert isinstance(p.state, Printing) and p.layer == 1
    p.layer_done()
    assert isinstance(p.state, Finished)


# ------------------------------------------------------------------ every state against every event

@pytest.mark.parametrize("name", table.STATE_NAMES)
@pytest.mark.parametrize("event", EVENTS)
def test_matrix_every_state_and_event_behaves_as_the_table_says(name, event):
    run, shop = at(name)
    before_state, n, h = run.state, len(run.transitions), list(run.history)
    expected = table.kind(name, event)
    if expected == "illegal":
        with pytest.raises(IllegalTransition):
            fire(run, event)
        assert run.state is before_state and len(run.transitions) == n and run.history == h
    elif expected == "quiet":
        fire(run, event)
        assert run.state is before_state and len(run.transitions) == n
    else:
        fire(run, event)
        assert len(run.transitions) == n + 1
        t = run.transitions[-1]
        assert (t.source, t.event) == (name, event)
        assert table.TABLE[(t.source, t.event, t.why)] == t.target == run.state.name


def test_matrix_the_table_and_the_state_classes_name_the_same_states_and_events():
    assert set(table.STATE_NAMES) == set(STATES)
    assert table.EVENTS == EVENTS


def every_story_run():
    runs = [story_yes()[0], story_no_then_yes()[0], story_late_yes()[0], story_two_refunds()[0], story_thinker()[0],
            story_restart()[0]]
    # the rows no story makes: a permanent tool error, giving up after retries, a timeout, cancels, a limit mid-act
    run, shop = make([ToolCall("x", "lookup_order", {"order_id": "NOPE"})])
    run.run()
    runs.append(run)
    run, shop = make([REFUND], max_retries=1)
    shop.faults += [Transient("timeout"), Transient("timeout")]
    run.run(), run.approve("t2"), run.run()
    runs.append(run)
    run, _ = at("waiting")
    run.expire()
    runs.append(run)
    for name in ("planning", "acting"):
        run, _ = at(name)
        run.cancel("stop")
        runs.append(run)
    run, shop = make([LOOKUP], max_steps=1)
    run.run()
    runs.append(run)
    return runs


def test_table_every_move_the_classes_make_is_a_row_in_the_table():
    for run in every_story_run():
        for t in run.transitions:
            assert table.TABLE.get((t.source, t.event, t.why)) == t.target, t


def test_table_every_row_in_the_table_is_made_by_some_run():
    made = {(t.source, t.event, t.why) for run in every_story_run() for t in run.transitions}
    assert made == set(table.TABLE)


def test_table_check_finds_no_problems():
    assert table.check() == []


def test_table_check_catches_a_state_that_can_never_end(monkeypatch):
    rows = {k: v for k, v in table.TABLE.items() if k[0] != "waiting"}
    rows[("waiting", "reject", "rejected")] = "waiting"
    monkeypatch.setattr(table, "TABLE", rows)
    assert "waiting can never end" in table.check()


def test_table_check_catches_an_unreachable_state(monkeypatch):
    rows = {k: v for k, v in table.TABLE.items() if v != "waiting"}
    monkeypatch.setattr(table, "TABLE", rows)
    assert "waiting can't be reached from planning" in table.check()


def test_table_mermaid_has_one_line_per_row():
    m = table.mermaid()
    assert m.startswith("stateDiagram-v2\n    [*] --> planning")
    assert "    waiting --> acting: approve" in m and "    planning --> waiting: risky tool" in m
    assert len(m.splitlines()) == len(table.TABLE) + 3


def test_table_run_knows_which_buttons_to_show():
    tr = table.TableRun()
    assert tr.allowed() == ["step", "cancel"]
    tr.fire("step", "risky tool")
    assert tr.allowed() == ["step", "approve", "reject", "cancel", "expire"]
    tr.fire("approve")
    assert tr.state == "acting"
    tr.fire("cancel")
    assert tr.allowed() == []


def test_table_run_refuses_an_ambiguous_or_illegal_move():
    tr = table.TableRun()
    with pytest.raises(ValueError, match="5 rows match"):
        tr.fire("step")
    with pytest.raises(ValueError, match="0 rows match"):
        tr.fire("approve")


# ------------------------------------------------------------------ the stories

def test_story_yes_waits_then_finishes_after_one_yes():
    run, shop, asked = story_yes()
    assert asked.id == "a2" and asked.tool == "refund"
    assert run.outcome == "completed" and shop.refunded == 1800 and len(shop.outbox) == 1
    assert run.path() == ["planning", "acting", "planning", "waiting", "acting", "planning", "acting", "planning", "done"]


def test_story_yes_retries_the_timeout_once_and_moves_the_money_once():
    run, shop, _ = story_yes()
    retries = [t for t in run.transitions if t.why == "transient, retry"]
    assert len(retries) == 1 and shop.refunds == [("LBL-1042", 1800)]
    assert any(h.startswith("refund try 1 failed: gateway timed out") for h in run.history)


def test_story_no_then_yes_replans_with_the_reason_in_the_history():
    run, shop, first, second = story_no_then_yes()
    assert (first.id, second.id) == ("a2", "a3")
    assert f"a person said no to {first.show()}: {HALF}" in run.history
    assert shop.refunds == [("LBL-1042", 900)] and "900 rupees" in shop.outbox[0][1]


def test_story_late_yes_is_refused_and_no_money_moves():
    run, shop, refused = story_late_yes()
    assert refused == "run-1: can't approve while done (cancelled)"
    assert run.outcome == "cancelled" and shop.refunded == 0 and shop.calls == 1


def test_story_two_refunds_asks_about_each_one():
    run, shop, asked = story_two_refunds()
    assert asked == ["r1", "r2"] and shop.refunds == [("LBL-1042", 1800)]
    assert run.answer == "refunded LBL-1042 and left LBL-1043 alone"


def test_story_thinker_stops_at_the_step_limit():
    run, planner = story_thinker()
    assert run.outcome == "failed" and planner.calls == 8 and run.steps == 8
    assert run.transitions[-1].why == "step limit"


def test_story_restart_carries_on_from_the_snapshot():
    run, shop, saved = story_restart()
    assert run.outcome == "completed" and shop.refunded == 1800
    assert json.loads(saved)["state"] == {"name": "waiting", "action": {"id": "a2", "tool": "refund",
                                                                        "args": {"order_id": "LBL-1042", "amount": 1800}}}


# ------------------------------------------------------------------ the rules each state keeps

def test_planning_think_stays_in_planning_and_costs_a_step():
    run, _ = make([Think("hmm"), Finish("ok")])
    run.step()
    assert run.state.name == "planning" and run.steps == 1 and run.history == ["thought: hmm"]
    assert run.transitions[-1].why == "think"


def test_planning_a_safe_tool_goes_straight_to_acting():
    run, _ = make([LOOKUP])
    run.step()
    assert isinstance(run.state, Acting) and run.state.action == LOOKUP and run.state.attempt == 1


def test_planning_a_risky_tool_waits_for_a_person():
    run, shop = make([REFUND])
    assert run.run() == "waiting"
    assert run.waiting_on == REFUND and shop.calls == 0


def test_planning_rejects_something_that_isnt_an_action():
    run, _ = make(["refund it please"])
    with pytest.raises(TypeError, match="not an action"):
        run.step()


def test_acting_a_permanent_error_goes_back_to_planning_with_the_error():
    run, _ = make([ToolCall("x", "lookup_order", {"order_id": "NOPE"}), Finish("couldn't find it")])
    run.step(), run.step()
    assert run.state.name == "planning" and run.history == ["lookup_order failed: no order NOPE"]
    assert run.transitions[-1].why == "tool error"


def test_acting_an_unknown_tool_is_a_tool_error_not_a_crash():
    run, _ = make([ToolCall("x", "delete_everything", {})])
    run.step(), run.step()
    assert run.history == ["delete_everything failed: no tool called delete_everything"]


def test_acting_retries_up_to_the_limit_then_gives_up():
    run, shop = make([REFUND], max_retries=2)
    shop.faults += [Transient("timeout")] * 3
    run.run(), run.approve("t2")
    for _ in range(3):
        run.step()
    assert [t.why for t in run.transitions[-3:]] == ["transient, retry", "transient, retry", "gave up"]
    assert run.history[-1] == "refund failed 3 times: timeout" and shop.refunded == 0


def test_acting_every_try_counts_against_the_step_budget():
    run, shop = make([REFUND], max_steps=3, max_retries=5)
    shop.faults += [Transient("timeout")] * 5
    run.run(), run.approve("t2"), run.run()
    assert run.outcome == "failed" and run.steps == 3


def test_acting_passes_one_idempotency_key_per_action_so_a_replay_pays_once():
    run, shop = at("waiting")
    run.approve("t2")
    snap = run.snapshot()            # saved in Acting: the process dies here, maybe mid-call
    run.step()                       # ...it did get through before the crash
    again = AgentRun.restore(snap, Scripted([]), Toolbox.for_shop(shop))
    again.step()                     # the restored run calls the gateway again
    assert shop.refunds == [("LBL-1042", 1800)] and "(already done)" in again.history[-1]


def test_waiting_step_does_nothing():
    run, shop = at("waiting")
    for _ in range(5):
        run.step()
    assert run.state.name == "waiting" and run.steps == 1 and shop.calls == 0


def test_waiting_approve_must_name_the_action():
    run, shop = at("waiting")
    with pytest.raises(IllegalTransition, match="can't approve a9; waiting on t2"):
        run.approve("a9")
    assert run.state.name == "waiting" and shop.calls == 0


def test_waiting_reject_must_name_the_action_too():
    run, _ = at("waiting")
    with pytest.raises(IllegalTransition, match="can't reject a9"):
        run.reject("a9", "no")


def test_waiting_approve_twice_is_refused_the_second_time():
    run, shop = at("waiting")
    run.approve("t2")
    with pytest.raises(IllegalTransition, match="can't approve while acting"):
        run.approve("t2")
    run.step()
    assert shop.refunds == [("LBL-1042", 1800)]


def test_waiting_the_approved_action_is_the_one_that_runs():
    run, shop = at("waiting")
    asked = run.waiting_on
    run.approve(asked.id)
    assert run.state.action is asked


def test_waiting_expire_ends_the_run_and_says_why():
    run, _ = at("waiting")
    run.expire()
    assert run.outcome == "timed_out" and run.answer == "nobody answered about t2"


def test_waiting_doesnt_count_against_the_budget_however_long_it_waits():
    run, _ = make([REFUND, Finish("done")], max_steps=2)
    run.run()
    for _ in range(100):
        run.step()
    run.approve("t2"), run.run()
    assert run.outcome == "failed" and run.steps == 2  # the budget went on the work, not the wait


@pytest.mark.parametrize("event", EVENTS)
def test_done_refuses_every_event(event):
    run, _ = at("done")
    with pytest.raises(IllegalTransition, match=r"while done \(cancelled\)"):
        fire(run, event)


def test_done_outcome_must_be_known():
    with pytest.raises(ValueError, match="outcome must be one of"):
        Done("finished-ish")


@pytest.mark.parametrize("name", ["planning", "acting", "waiting"])
def test_cancel_is_legal_from_every_live_state(name):
    run, shop = at(name)
    run.cancel("changed my mind")
    assert run.outcome == "cancelled" and run.answer == "changed my mind"


def test_run_always_stops_even_if_the_planner_never_does():
    run, planner = AgentRun("loop", thinker(10_000), world()[1], max_steps=25), None
    assert run.run() == "done" and run.steps == 25


def test_state_data_lives_on_the_state_and_goes_with_it():
    run, _ = at("waiting")
    run.reject("t2", "no")
    assert isinstance(run.state, Planning) and run.waiting_on is None and not hasattr(run.state, "action")


def test_states_compare_by_kind_and_data():
    assert Acting(LOOKUP, 2) == Acting(LOOKUP, 2) != Acting(LOOKUP, 1)
    assert WaitingForHuman(REFUND) != Acting(REFUND)
    assert Planning() == Planning()


def test_a_new_state_gets_every_event_refused_but_cancel():
    class Paused(State):
        name = "paused"
    run, _ = make([LOOKUP])
    run.state = Paused()
    for event in ("step", "approve", "reject", "expire"):
        with pytest.raises(IllegalTransition, match="while paused"):
            fire(run, event)
    run.cancel("stop")
    assert run.outcome == "cancelled"


# ------------------------------------------------------------------ the context

def test_context_transitions_chain_and_are_numbered():
    run, *_ = story_no_then_yes()
    for i, t in enumerate(run.transitions):
        assert t.n == i + 1
        if i:
            assert t.source == run.transitions[i - 1].target
    assert run.transitions[0].source == "planning"


def test_context_subscribers_hear_every_transition_in_order():
    run, _ = make([LOOKUP, REFUND])
    heard = []
    run.subscribe(lambda t, r: heard.append((t.source, t.target, r.state.name)))
    run.run()
    assert heard == [("planning", "acting", "acting"), ("acting", "planning", "planning"), ("planning", "waiting", "waiting")]


def test_context_unsubscribe_stops_the_calls():
    run, _ = make([LOOKUP, Finish("ok")])
    heard = []
    stop = run.subscribe(lambda t, r: heard.append(t.n))
    run.step()
    stop()
    run.run()
    assert heard == [1]


def test_context_outcome_and_answer_are_none_until_done():
    run, _ = at("waiting")
    assert run.outcome is None and run.answer is None
    run.expire()
    assert run.outcome == "timed_out"


def test_context_transition_show_reads_like_a_log_line():
    assert Transition(3, "planning", "step", "waiting", "risky tool").show() == " 3  planning --step: risky tool--> waiting"


@pytest.mark.parametrize("name", table.STATE_NAMES)
def test_snapshot_round_trips_through_json_in_every_state(name):
    run, shop = at(name)
    snap = json.loads(json.dumps(run.snapshot()))
    again = AgentRun.restore(snap, Scripted([]), Toolbox.for_shop(shop))
    assert again.state == run.state and again.transitions == run.transitions
    assert (again.id, again.steps, again.history, again.max_steps) == (run.id, run.steps, run.history, run.max_steps)


def test_snapshot_of_an_unknown_state_is_refused():
    run, shop = at("planning")
    snap = run.snapshot()
    snap["state"] = {"name": "thinking-really-hard"}
    with pytest.raises(ValueError, match="unknown state"):
        AgentRun.restore(snap, Scripted([]), Toolbox.for_shop(shop))


def test_snapshot_doesnt_hold_the_planner_or_the_tools():
    run, _ = at("waiting")
    assert set(run.snapshot()) == {"id", "goal", "max_steps", "max_retries", "steps", "history", "transitions", "state"}


def test_from_history_planner_keeps_nothing_between_calls():
    p = FromHistory(refund_rules)
    assert p.next(GOAL, []) == p.next(GOAL, []) == ToolCall("a1", "lookup_order", {"order_id": "LBL-1042"})
    assert p.calls == 2


def test_scripted_planner_finishes_past_the_end_of_its_script():
    p = Scripted([Think("x")])
    p.next("", []), p.next("", [])
    assert p.next("", []) == Finish("nothing left to do") and p.calls == 3


# ------------------------------------------------------------------ the tools

def test_tools_refund_honours_the_idempotency_key():
    shop = Shop.sample()
    assert shop.refund("LBL-1042", 100, key="k") == "refund #1: 100 rupees to Asha"
    assert shop.refund("LBL-1042", 100, key="k") == "refund #1 (already done)"
    assert shop.refunded == 100


def test_tools_refund_wont_go_over_the_price():
    shop = Shop.sample()
    shop.refund("LBL-1042", 1800)
    with pytest.raises(Permanent, match="0 left"):
        shop.refund("LBL-1042", 1)


def test_tools_only_refund_is_risky():
    assert Toolbox.for_shop(Shop.sample()).risky == {"refund"}


# ------------------------------------------------------------------ characterisation tests for before.py

def test_bug1_before_runs_a_refund_after_the_run_was_cancelled():
    run, shop = story_late_yes_before()
    assert shop.refunds == [("LBL-1042", 1800)] and run.outcome == "completed"


def test_bug1_fixed_the_cancelled_run_refuses_the_late_yes():
    run, shop, refused = story_late_yes()
    assert "can't approve while done" in refused and shop.refunds == []


def test_bug2_before_asks_once_and_refunds_twice():
    run, shop, asked = story_two_refunds_before()
    assert asked == 1 and shop.refunds == [("LBL-1042", 1800), ("LBL-1043", 2400)]
    assert run.approved is True


def test_bug2_fixed_every_risky_action_is_asked_about():
    run, shop, asked = story_two_refunds()
    assert asked == ["r1", "r2"] and shop.refunded == 1800


def test_bug3_before_lets_a_thinking_planner_run_past_the_limit():
    run, planner = story_thinker_before()
    assert planner.calls == 51 and run.outcome == "completed" and run.steps == 0


def test_bug3_fixed_the_limit_counts_every_step_that_does_work():
    run, planner = story_thinker()
    assert planner.calls == 8 and run.outcome == "failed"


def test_before_and_after_agree_when_nobody_cancels_and_there_is_one_refund():
    shop_a, tools_a = world(timeout_once=True)
    old = before.AgentRun(GOAL, FromHistory(refund_rules), tools_a)
    old.run(), old.approve(), old.run()
    new, shop_b, _ = story_yes()
    assert (old.outcome, old.answer) == (new.outcome, new.answer)
    assert shop_a.refunds == shop_b.refunds and shop_a.outbox == shop_b.outbox


def test_before_reject_outside_waiting_is_silently_ignored():
    shop, tools = world()
    run = before.AgentRun(GOAL, FromHistory(refund_rules), tools)
    run.reject("no")  # nothing happens, and nothing says so
    assert run.status == "planning" and run.history == []
