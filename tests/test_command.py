"""Tests for part 7: Command. Run with `python -m pytest -q`."""
import contextlib
import dataclasses
import io
import json
from dataclasses import dataclass
from typing import ClassVar

import pytest

from command import before
from command.classic import EMPTY, FillRow, Grid, Macro, Pad, PlaceDot, flower, session
from command.commands import (
    TOOLS,
    BadToolCall,
    Command,
    LookupOrder,
    NotUndoable,
    OpenTicket,
    Refund,
    ReserveStock,
    SendEmail,
    SetStatus,
    from_record,
    from_tool_call,
    tool_schemas,
)
from command.demo import BAD_DAY, KABIR, MEERA, call, compare_before, plan, run, state
from command.runner import (
    Outcome,
    PlanError,
    Policy,
    Rule,
    Runner,
    Status,
    Verdict,
    check_plan,
    committed,
    replay,
    shop_policy,
)
from command.shop import Declined, GatewayTimeout, NotFound, OutOfStock, sample_workshop


def one_of_each():
    """One instance of every tool, valid against sample_workshop()."""
    yield LookupOrder("LBL-1042")
    yield SetStatus("LBL-1042", "refunded")
    yield ReserveStock("shadow-puzzle", 1)
    yield OpenTicket("LBL-1042", "collect the cracked puzzle")
    yield Refund("LBL-1042", 899)
    yield SendEmail("meera@example.in", "Hello", "Your refund is on its way.")


EVERY = list(one_of_each())
IDS = [c.tool for c in EVERY]


@dataclass(frozen=True)
class Explode(Command):
    """A command with a bug in it."""

    tool: ClassVar[str] = "explode"

    def execute(self, shop):
        return {}["nope"], {}


# ---------------------------------------------------------------- the classic GoF version

def test_classic_undo_and_redo_walk_the_history():
    shots = session()
    assert shots[0] == shots[2]  # undo took the border back off
    assert shots[1] == shots[3]  # redo put it back
    assert shots[1].splitlines()[0] == "s s s s s"


def test_classic_macro_undoes_all_five_dots_in_one_press():
    grid, pad = Grid(), Pad()
    pad.press(flower(grid, 2, 2))
    assert len(grid.cells) == 5
    pad.undo()
    assert grid.cells == {}


def test_classic_place_dot_remembers_what_was_there():
    grid, pad = Grid(), Pad()
    pad.press(PlaceDot(grid, 0, 0, "teal"))
    pad.press(PlaceDot(grid, 0, 0, "orange"))
    pad.undo()
    assert grid.get(0, 0) == "teal"
    pad.undo()
    assert grid.get(0, 0) == EMPTY


def test_classic_fill_row_restores_a_mixed_row():
    grid, pad = Grid(), Pad()
    pad.press(PlaceDot(grid, 1, 3, "teal"))
    pad.press(FillRow(grid, 1, "sand"))
    pad.undo()
    assert [grid.get(1, c) for c in range(5)] == [EMPTY, EMPTY, EMPTY, "teal", EMPTY]


def test_classic_macro_undo_goes_newest_first():
    # Two dots on the same cell: undoing oldest-first would leave the first colour behind.
    grid = Grid()
    m = Macro(PlaceDot(grid, 0, 0, "teal"), PlaceDot(grid, 0, 0, "orange"))
    m.execute()
    m.undo()
    assert grid.get(0, 0) == EMPTY


def test_classic_a_new_press_clears_redo():
    grid, pad = Grid(), Pad()
    pad.press(PlaceDot(grid, 0, 0, "teal"))
    pad.undo()
    pad.press(PlaceDot(grid, 1, 1, "orange"))
    assert pad.redo() is False


def test_classic_undo_with_nothing_done_says_so():
    assert Pad().undo() is False and Pad().redo() is False


def test_classic_off_the_grid_raises_and_nothing_is_recorded():
    grid, pad = Grid(), Pad()
    with pytest.raises(IndexError):
        pad.press(PlaceDot(grid, 9, 9, "teal"))
    assert pad.done == []


# ---------------------------------------------------------------- commands are data

def test_commands_are_frozen():
    r = Refund("LBL-1042", 899)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.amount = 1


def test_every_command_gets_its_own_id_and_equality_ignores_it():
    a, b = Refund("LBL-1042", 899), Refund("LBL-1042", 899)
    assert a.id != b.id
    assert a == b


@pytest.mark.parametrize("cmd", EVERY, ids=IDS)
def test_to_record_and_from_record_round_trip_with_the_same_id(cmd):
    rec = cmd.to_record()
    json.dumps(rec)  # plain data
    back = from_record(rec)
    assert back == cmd and back.id == cmd.id and type(back) is type(cmd)


def test_the_registry_has_every_tool_once():
    assert sorted(TOOLS) == sorted(IDS)


def test_tool_schemas_come_from_the_classes():
    schemas = {s["name"]: s for s in tool_schemas()}
    assert set(schemas) == set(TOOLS)
    refund = schemas["refund"]["parameters"]
    assert refund["properties"] == {"order_id": {"type": "string"}, "amount": {"type": "integer"}}
    assert refund["required"] == ["order_id", "amount"]
    assert schemas["reserve_stock"]["parameters"]["required"] == ["sku"]  # qty has a default
    assert all(s["description"] for s in schemas.values())


# ---------------------------------------------------------------- tool calls in, commands out

def test_from_tool_call_takes_json_string_arguments():
    cmd = from_tool_call(call("refund", order_id="LBL-1042", amount=899))
    assert cmd == Refund("LBL-1042", 899)


def test_from_tool_call_takes_dict_arguments_and_uses_defaults():
    assert from_tool_call({"name": "reserve_stock", "arguments": {"sku": "gear-cube"}}) == ReserveStock("gear-cube", 1)


@pytest.mark.parametrize("bad, words", [
    ({"name": "delete_order", "arguments": "{}"}, "unknown tool"),
    ({"name": "refund", "arguments": '{"order_id": "LBL-1042"}'}, "missing argument 'amount'"),
    ({"name": "refund", "arguments": '{"order_id": "LBL-1042", "amount": 899, "to": "x"}'}, "unknown arguments"),
    ({"name": "refund", "arguments": '{"order_id": "LBL-1042", "amount": "899"}'}, "should be integer"),
    ({"name": "refund", "arguments": '{"order_id": "LBL-1042", "amount": true}'}, "should be integer"),
    ({"name": "refund", "arguments": '{"order_id": "LBL-1042", "amount": 8'}, "aren't a JSON object"),
    ({"name": "refund", "arguments": '[1, 2]'}, "aren't a JSON object"),
])
def test_from_tool_call_refuses_bad_calls(bad, words):
    with pytest.raises(BadToolCall, match=words):
        from_tool_call(bad)


# ---------------------------------------------------------------- one contract for every command

@pytest.mark.parametrize("cmd", [c for c in EVERY if c.undoable], ids=[c.tool for c in EVERY if c.undoable])
def test_undo_puts_the_workshop_back(cmd):
    shop = sample_workshop()
    snap = state(shop)
    receipt = cmd.run(shop)
    cmd.undo(shop, receipt.memo)
    assert state(shop) == snap


@pytest.mark.parametrize("cmd", [c for c in EVERY if not c.undoable], ids=[c.tool for c in EVERY if not c.undoable])
def test_commands_that_cant_be_undone_say_so(cmd):
    shop = sample_workshop()
    receipt = cmd.run(shop)
    with pytest.raises(NotUndoable):
        cmd.undo(shop, receipt.memo)


@pytest.mark.parametrize("cmd", [c for c in EVERY if c.retry_safe], ids=[c.tool for c in EVERY if c.retry_safe])
def test_retry_safe_means_twice_is_the_same_as_once(cmd):
    once, twice = sample_workshop(), sample_workshop()
    cmd.run(once)
    cmd.run(twice)
    try:
        cmd.run(twice)
    except Declined:  # the shop's own books catch a second refund once the first reply arrived
        pass
    assert state(twice) == state(once)


def test_send_email_isnt_retry_safe_because_it_isnt():
    shop = sample_workshop()
    cmd = SendEmail("meera@example.in", "Hi", "...")
    cmd.run(shop)
    cmd.run(shop)
    assert len(shop.outbox) == 2
    assert SendEmail.retry_safe is False


def test_reads_change_nothing():
    shop = sample_workshop()
    snap = state(shop)
    result = LookupOrder("LBL-1042").run(shop).result
    assert result["price"] == 899 and state(shop) == snap


# ---------------------------------------------------------------- the policy

def test_policy_reads_go_through():
    assert shop_policy().decide(LookupOrder("LBL-1042"), sample_workshop())[0] is Verdict.AUTO


@pytest.mark.parametrize("amount, verdict", [(500, Verdict.AUTO), (501, Verdict.ASK), (899, Verdict.ASK)])
def test_policy_refund_limit(amount, verdict):
    assert shop_policy(500).decide(Refund("LBL-1042", amount), sample_workshop())[0] is verdict


def test_policy_denies_email_to_a_stranger_before_any_auto_rule():
    v, why = shop_policy().decide(SendEmail("x@not-the-shop.example", "s", "b"), sample_workshop())
    assert v is Verdict.DENY and "customers on file" in why


def test_policy_a_tool_nobody_wrote_a_rule_for_needs_a_person():
    @dataclass(frozen=True)
    class Shred(Command):
        """Shred the paperwork."""
        tool: ClassVar[str] = "shred"
        undoable: ClassVar[bool] = False
    assert shop_policy().decide(Shred(), sample_workshop()) == (Verdict.ASK, "no rule covers it")


def test_policy_first_matching_rule_wins():
    assert Policy([]).decide(Refund("LBL-1042", 1), sample_workshop())[0] is Verdict.ASK
    p = Policy([Rule(lambda c, s: True, Verdict.DENY, "first"), Rule(lambda c, s: True, Verdict.AUTO, "second")])
    assert p.decide(Refund("LBL-1042", 1), sample_workshop()) == (Verdict.DENY, "first")


# ---------------------------------------------------------------- plans

def test_check_plan_accepts_irreversible_steps_last():
    check_plan(plan(MEERA))


def test_check_plan_refuses_a_change_after_a_step_that_cant_be_undone():
    with pytest.raises(PlanError, match="can't be undone; put the steps"):
        check_plan([SendEmail("kabir@example.in", "s", "b"), SetStatus("LBL-1047", "replacing")])


def test_check_plan_allows_a_read_after_the_point_of_no_return():
    check_plan([Refund("LBL-1047", 100), LookupOrder("LBL-1047")])


@pytest.mark.parametrize("cmds", [[], "dup"])
def test_check_plan_refuses_empty_and_duplicate_plans(cmds):
    if cmds == "dup":
        c = SetStatus("LBL-1047", "x")
        cmds = [c, c]
    with pytest.raises(PlanError):
        check_plan(cmds)


def test_a_refused_plan_is_never_recorded():
    runner = Runner(sample_workshop())
    with pytest.raises(PlanError):
        runner.submit(SendEmail("kabir@example.in", "s", "b"), SetStatus("LBL-1047", "replacing"))
    assert runner.plans == [] and runner.journal.records == []


# ---------------------------------------------------------------- the queue and approval

def test_a_plan_that_needs_a_person_waits_and_nothing_runs():
    shop = sample_workshop()
    snap = state(shop)
    runner = Runner(shop)
    p = runner.submit(*plan(MEERA))
    assert p.status is Status.WAITING and runner.waiting() == [p]
    assert runner.run() == []
    assert state(shop) == snap


def test_approved_plans_run_in_the_order_they_were_queued():
    runner = Runner(sample_workshop())
    p1 = runner.submit(*plan(MEERA))
    p2 = runner.submit(SetStatus("LBL-1047", "packed"))
    runner.approve(p1.id, by="Priya")
    assert [p.id for p in runner.run()] == [p2.id, p1.id]
    assert p1.status is p2.status is Status.DONE


def test_reject_keeps_it_from_ever_running():
    shop = sample_workshop()
    runner = Runner(shop)
    p = runner.submit(*plan(MEERA))
    runner.reject(p.id, by="Priya", why="send a replacement instead")
    runner.run()
    assert p.status is Status.REJECTED and shop.payments.refunds == []
    with pytest.raises(ValueError):
        runner.approve(p.id, by="Priya")


def test_a_denied_plan_cant_be_approved():
    runner = Runner(sample_workshop())
    p = runner.submit(SendEmail("x@not-the-shop.example", "s", "b"))
    assert p.status is Status.REJECTED
    with pytest.raises(ValueError):
        runner.approve(p.id, by="Priya")


def test_approving_an_unknown_plan_is_a_key_error():
    with pytest.raises(KeyError):
        Runner(sample_workshop()).approve("p99", by="Priya")


def test_preview_runs_nothing_and_flags_what_cant_be_undone():
    shop = sample_workshop()
    snap = state(shop)
    lines = Runner(shop).preview(plan(MEERA))
    assert state(shop) == snap
    assert len(lines) == 5
    assert "ask: refunds over ₹500 need a person" in lines[3] and "can't be undone" in lines[3]
    assert "can't be undone" not in lines[1]


# ---------------------------------------------------------------- retries

def approved(shop, *cmds, retries=2):
    runner = Runner(shop, retries=retries)
    p = runner.submit(*cmds)
    if p.status is Status.WAITING:
        runner.approve(p.id, by="test")
    runner.run()
    return runner, p


def test_timeout_after_paying_is_retried_with_the_same_key_and_pays_once():
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("lost"), after=True)
    _, p = approved(shop, Refund("LBL-1042", 899))
    assert p.steps[0].attempts == 2 and p.status is Status.DONE
    assert shop.payments.refunded("LBL-1042") == 899 and len(shop.payments.refunds) == 1
    assert shop.order("LBL-1042").refunded == 899  # the books agree with the gateway


def test_timeout_before_paying_is_retried_and_pays_once():
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("busy"))
    _, p = approved(shop, Refund("LBL-1042", 899))
    assert p.status is Status.DONE and len(shop.payments.refunds) == 1


def test_retries_run_out_and_the_outcome_is_unknown():
    shop = sample_workshop()
    for _ in range(3):
        shop.payments.fail_next(GatewayTimeout("down"))
    runner, p = approved(shop, SetStatus("LBL-1042", "refunded"), Refund("LBL-1042", 899))
    assert p.steps[1].outcome is Outcome.UNKNOWN and p.steps[1].attempts == 3
    assert p.status is Status.ROLLED_BACK and shop.order("LBL-1042").status == "delivered"
    assert any("check by hand" in n for n in p.notes)


def test_a_timeout_on_something_not_retry_safe_is_not_retried():
    shop = sample_workshop()
    shop.email_faults.append(GatewayTimeout("smtp"))
    _, p = approved(shop, SendEmail("meera@example.in", "s", "b"))
    assert p.steps[0].attempts == 1 and p.steps[0].outcome is Outcome.UNKNOWN


def test_permanent_errors_are_not_retried():
    shop = sample_workshop()
    _, p = approved(shop, Refund("LBL-1042", 5000))
    assert p.steps[0].attempts == 1 and p.steps[0].outcome is Outcome.FAILED and "Declined" in p.steps[0].error


def test_zero_retries_means_one_attempt():
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("busy"))
    _, p = approved(shop, Refund("LBL-1042", 899), retries=0)
    assert p.steps[0].attempts == 1 and p.steps[0].outcome is Outcome.UNKNOWN


# ---------------------------------------------------------------- rollback

def test_a_plan_that_fails_halfway_rolls_back_newest_first():
    shop = sample_workshop()
    snap = state(shop)
    runner, p = approved(shop, *plan(KABIR))
    assert p.status is Status.ROLLED_BACK
    assert p.outcomes() == ["undone", "undone", "failed", "skipped"]
    assert state(shop) == snap and shop.outbox == []
    undone = [r["command"]["tool"] for r in runner.journal.records if r["event"] == "undone"]
    assert undone == ["open_ticket", "set_status"]


def test_a_bug_in_a_command_fails_the_step_and_rolls_back():
    shop = sample_workshop()
    _, p = approved(shop, SetStatus("LBL-1047", "replacing"), Explode())
    assert p.status is Status.ROLLED_BACK and "a bug" in p.steps[1].error
    assert shop.order("LBL-1047").status == "delivered"


def test_past_the_point_of_no_return_it_stops_and_keeps_what_ran():
    shop = sample_workshop()
    shop.email_faults.append(Declined("mailbox full"))
    runner, p = approved(shop, SetStatus("LBL-1047", "refunded"), Refund("LBL-1047", 450), SendEmail("kabir@example.in", "s", "b"))
    assert p.status is Status.PARTIAL
    assert p.outcomes() == ["done", "done", "failed"]
    assert shop.order("LBL-1047").status == "refunded" and shop.payments.refunded("LBL-1047") == 450


def test_rolled_back_steps_dont_go_on_the_undo_stack():
    runner, _ = approved(sample_workshop(), *plan(KABIR))
    assert runner.history == []


# ---------------------------------------------------------------- undo

def test_undo_last_undoes_the_most_recent_step():
    shop = sample_workshop()
    runner, _ = approved(shop, SetStatus("LBL-1047", "packed"))
    runner.submit(SetStatus("LBL-1047", "shipped"))
    runner.run()
    assert runner.undo_last() == SetStatus("LBL-1047", "shipped")
    assert shop.order("LBL-1047").status == "packed"
    runner.undo_last()
    assert shop.order("LBL-1047").status == "delivered"


def test_undo_stops_at_a_step_that_cant_be_undone_and_changes_nothing():
    shop = sample_workshop()
    runner, _ = approved(shop, *plan(MEERA))
    before_state = state(shop)
    with pytest.raises(NotUndoable, match="that needs a new command"):
        runner.undo_last()
    assert state(shop) == before_state and len(runner.history) == 5


def test_nothing_to_undo():
    with pytest.raises(IndexError):
        Runner(sample_workshop()).undo_last()


def test_undo_is_journaled_against_the_right_plan():
    runner = Runner(sample_workshop())
    runner.submit(SetStatus("LBL-1047", "packed"))
    runner.submit(SetStatus("LBL-1047", "packed"))  # equal, but a different command in a different plan
    runner.run()
    runner.undo_last()
    assert runner.journal.records[-1]["event"] == "undone" and runner.journal.records[-1]["plan"] == "p2"


# ---------------------------------------------------------------- the journal

def test_every_journal_line_is_json():
    _, runner = run()
    lines = runner.journal.to_jsonl().splitlines()
    assert len(lines) == len(runner.journal.records)
    assert [json.loads(line)["seq"] for line in lines] == list(range(1, len(lines) + 1))


def test_committed_leaves_out_failed_undone_and_rolled_back_commands():
    runner, _ = approved(sample_workshop(), *plan(KABIR))
    assert committed(runner.journal.to_jsonl()) == []
    runner.submit(SetStatus("LBL-1047", "packed"))
    runner.run()
    assert committed(runner.journal.to_jsonl()) == [SetStatus("LBL-1047", "packed")]
    runner.undo_last()
    assert committed(runner.journal.to_jsonl()) == []


def test_replaying_the_journal_rebuilds_the_workshop():
    _, runner = run()
    fresh = sample_workshop()
    replay(committed(runner.journal.to_jsonl()), fresh)
    assert state(fresh) == state(runner.shop)


def test_the_journal_records_the_retry():
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("lost"), after=True)
    runner, _ = approved(shop, Refund("LBL-1042", 899))
    events = [r["event"] for r in runner.journal.records]
    assert events == ["submitted", "waiting", "approved", "retrying", "done", "finished"]


# ---------------------------------------------------------------- the demo

def test_demo_runs_and_tells_the_story():
    text, runner = run()
    assert "refund ₹899 on LBL-1042 after 2 tries" in text
    assert "p2: rolled back" in text
    assert "refused before it was a command: unknown tool 'delete_order'" in text
    assert "emails only go to customers on file" in text
    assert "same state as the live workshop: True" in text
    s = state(runner.shop)
    assert s["gateway"] == [("LBL-1042", 899), ("LBL-1047", 450)]


def test_demo_bad_day_never_reaches_the_workshop():
    shop = sample_workshop()
    snap = state(shop)
    runner = Runner(shop)
    for c in BAD_DAY:
        with contextlib.suppress(BadToolCall):
            runner.submit(from_tool_call(c))
    runner.run()
    assert state(shop) == snap


def test_compare_before_shows_all_three_bugs():
    text = compare_before()
    assert "[('LBL-1042', 899), ('LBL-1042', 899)]" in text
    assert "status 'replacing'" in text
    assert "emails sent ['meera@example.in']" in text


# ---------------------------------------------------------------- before.py, pinned down

def test_before_retry_pays_twice():
    """Bug 1. The gateway paid and the reply was lost; the loop tried again with no key."""
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("lost"), after=True)
    r = before.run_tool_calls(MEERA, before.ShopTools(shop))
    assert r["ok"] is True
    assert shop.payments.refunded("LBL-1042") == 1798 and shop.order("LBL-1042").refunded == 899


def test_before_failure_halfway_leaves_earlier_steps_done():
    """Bug 2. Out of stock at step 3: the status change and the ticket stay."""
    shop = sample_workshop()
    r = before.run_tool_calls(KABIR, before.ShopTools(shop))
    assert r["ok"] is False
    assert shop.order("LBL-1047").status == "replacing"
    assert [t["open"] for t in shop.tickets.values()] == [True]


def test_before_dry_run_sends_the_email():
    """Bug 3. Every tool must remember what dry_run means. send_email forgot to return."""
    shop = sample_workshop()
    with contextlib.redirect_stdout(io.StringIO()):
        before.run_tool_calls(MEERA, before.ShopTools(shop), dry_run=True)
    assert shop.payments.refunds == [] and [e.to for e in shop.outbox] == ["meera@example.in"]


def test_the_runner_fixes_all_three():
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("lost"), after=True)
    approved(shop, *plan(MEERA))
    assert shop.payments.refunded("LBL-1042") == 899  # 1: paid once
    shop = sample_workshop()
    approved(shop, *plan(KABIR))
    assert shop.order("LBL-1047").status == "delivered"  # 2: rolled back
    shop = sample_workshop()
    Runner(shop).preview(plan(MEERA))
    assert shop.outbox == []  # 3: a preview runs nothing, so nothing can forget


def test_errors_carry_their_kind():
    shop = sample_workshop()
    with pytest.raises(NotFound):
        shop.order("LBL-0000")
    with pytest.raises(OutOfStock):
        shop.reserve("gear-cube", 1)
