"""The invoker. It never calls a tool directly: it's handed commands, and decides when and whether they run.

    Policy        who has to say yes: first matching rule wins (auto, ask a person, or deny)
    Runner        submit a plan (a list of commands), wait for approval if the policy asks, run the queue,
                  retry what's safe to retry, roll back a plan that fails halfway, undo the last thing
    Journal       an append-only log of everything that happened, as plain records you could write to JSONL

None of this knows what a refund is. It knows that a command can run, might be undoable, and might be
safe to retry, and that's enough to do all of the above for any tool anyone adds later.
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .commands import Command, Done, NotUndoable, Refund, SendEmail, from_record
from .shop import Permanent, Transient, Workshop


# ------------------------------------------------------------------ who has to say yes

class Verdict(str, Enum):
    AUTO = "auto"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class Rule:
    applies: Callable[[Command, Workshop], bool]
    verdict: Verdict
    reason: str


class Policy:
    """A list of rules, tried in order; the first that applies decides. (That's part 6's Chain of
    Responsibility in its list form, deciding about part 7's commands.) Anything no rule covers gets
    the default, which is ASK: a tool someone adds next month needs a person until someone writes a rule."""

    def __init__(self, rules: list[Rule], default: Verdict = Verdict.ASK) -> None:
        self.rules, self.default = list(rules), default

    def decide(self, cmd: Command, shop: Workshop) -> tuple[Verdict, str]:
        for rule in self.rules:
            if rule.applies(cmd, shop):
                return rule.verdict, rule.reason
        return self.default, "no rule covers it"


def shop_policy(refund_limit: int = 500) -> Policy:
    return Policy([
        Rule(lambda c, s: c.reads_only, Verdict.AUTO, "reads change nothing"),
        Rule(lambda c, s: isinstance(c, SendEmail) and c.to not in s.customers(), Verdict.DENY,
             "emails only go to customers on file"),
        Rule(lambda c, s: isinstance(c, Refund) and c.amount > refund_limit, Verdict.ASK,
             f"refunds over ₹{refund_limit} need a person"),
        Rule(lambda c, s: isinstance(c, Refund), Verdict.AUTO, f"refunds up to ₹{refund_limit} go through"),
        Rule(lambda c, s: isinstance(c, SendEmail), Verdict.AUTO, "to a customer on file"),
        Rule(lambda c, s: c.undoable, Verdict.AUTO, "can be undone"),
    ])


# ------------------------------------------------------------------ plans and what happened to them

class PlanError(ValueError):
    """A plan that can't be run safely as written. Nothing ran."""


class Status(str, Enum):
    WAITING = "waiting for a person"
    QUEUED = "queued"
    REJECTED = "rejected"
    DONE = "done"
    ROLLED_BACK = "rolled back"
    PARTIAL = "stopped past the point of no return"


class Outcome(str, Enum):
    DONE = "done"
    FAILED = "failed"
    UNKNOWN = "unknown"  # a timeout on something that isn't safe to retry: it may or may not have happened
    UNDONE = "undone"
    SKIPPED = "skipped"  # never ran, because an earlier step failed


@dataclass
class Step:
    command: Command
    verdict: Verdict = Verdict.AUTO
    reason: str = ""
    outcome: Outcome | None = None
    attempts: int = 0
    result: Any = None
    error: str = ""


@dataclass
class Plan:
    id: str
    steps: list[Step]
    status: Status = Status.QUEUED
    notes: list[str] = field(default_factory=list)  # why it waits, why it was refused, what a person should check

    @property
    def commands(self) -> list[Command]:
        return [s.command for s in self.steps]

    def outcomes(self) -> list[str]:
        return [s.outcome.value if s.outcome else "-" for s in self.steps]


def check_plan(commands: list[Command]) -> None:
    """Refuse a plan whose steps can't be rolled back cleanly.

    The rule: once a step that can't be undone has run, no step that changes anything may follow it. If
    one did and then failed, we'd have to roll back the steps around a refund (or an email) that stands.
    So the steps that can't be undone go last, and the first of them is the point of no return.
    """
    if not commands:
        raise PlanError("a plan needs at least one command")
    ids = [c.id for c in commands]
    if len(set(ids)) != len(ids):
        raise PlanError("the same command appears twice in a plan")
    wall: tuple[int, Command] | None = None
    for i, c in enumerate(commands, 1):
        if c.reads_only:
            continue
        if not c.undoable:
            wall = wall or (i, c)
        elif wall is not None:
            raise PlanError(f"step {i} ({c.describe()}) comes after step {wall[0]} ({wall[1].describe()}), which can't be "
                            f"undone; put the steps that can't be undone last")


# ------------------------------------------------------------------ the journal

class Journal:
    """Append-only. Every record is plain data, so it can go to a file, a table or a queue as it is."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, event: str, plan: Plan, cmd: Command | None = None, **detail: Any) -> None:
        rec: dict[str, Any] = {"seq": len(self.records) + 1, "event": event, "plan": plan.id}
        if cmd is not None:
            rec["command"] = cmd.to_record()
        rec.update(detail)
        self.records.append(rec)

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(r, ensure_ascii=False) for r in self.records)

    def lines(self) -> list[str]:
        out = []
        for r in self.records:
            what = r["command"]["id"] + " " + r["command"]["tool"] if "command" in r else ""
            extra = "  ".join(f"{k}={v}" for k, v in r.items() if k not in ("seq", "event", "plan", "command"))
            out.append(f"{r['seq']:>3} {r['plan']:<3} {r['event']:<9} {what:<20} {extra}".rstrip())
        return out


def committed(jsonl: str) -> list[Command]:
    """The commands that ran and stayed run, rebuilt from a journal, in the order they ran.

    Because commands are data, the log isn't just a record of what happened: it's the list of things to
    do again, to rebuild a test workshop and reproduce a customer's afternoon exactly.
    """
    done: dict[str, Command] = {}
    for line in jsonl.splitlines():
        rec = json.loads(line)
        if rec["event"] == "done":
            cmd = from_record(rec["command"])
            done[cmd.id] = cmd
        elif rec["event"] == "undone":
            done.pop(rec["command"]["id"], None)
    return list(done.values())


def replay(commands: list[Command], shop: Workshop) -> None:
    """Run commands straight onto a workshop, no policy, no journal. For a test copy only: replaying a
    refund or an email against the real world does it again (well, the refund's key saves you there)."""
    for cmd in commands:
        cmd.run(shop)


# ------------------------------------------------------------------ the runner

class Runner:
    def __init__(self, shop: Workshop, policy: Policy | None = None, *, retries: int = 2) -> None:
        self.shop = shop
        self.policy = policy or shop_policy()
        self.retries = retries
        self.journal = Journal()
        self.plans: list[Plan] = []
        self.queue: deque[Plan] = deque()
        self.history: list[Done] = []  # the undo stack: receipts of steps that ran and stayed run

    # -- before anything runs

    def preview(self, commands: list[Command]) -> list[str]:
        """The dry run. Nothing runs, so no tool has to remember to check a flag."""
        out = []
        for i, c in enumerate(commands, 1):
            verdict, why = self.policy.decide(c, self.shop)
            flag = "" if c.undoable or c.reads_only else "   (can't be undone)"
            out.append(f"{i}. {c.describe():<38} {verdict.value}: {why}{flag}")
        return out

    def submit(self, *commands: Command) -> Plan:
        check_plan(list(commands))
        plan = Plan(f"p{len(self.plans) + 1}", [Step(c, *self.policy.decide(c, self.shop)) for c in commands])
        self.plans.append(plan)
        self.journal.add("submitted", plan, steps=len(commands))
        denied = [s for s in plan.steps if s.verdict is Verdict.DENY]
        asks = [s for s in plan.steps if s.verdict is Verdict.ASK]
        if denied:
            plan.status = Status.REJECTED
            plan.notes = [f"{s.command.describe()}: {s.reason}" for s in denied]
            self.journal.add("rejected", plan, why="; ".join(plan.notes))
        elif asks:
            plan.status = Status.WAITING
            plan.notes = [f"{s.command.describe()}: {s.reason}" for s in asks]
            self.journal.add("waiting", plan, why="; ".join(plan.notes))
        else:
            self.queue.append(plan)
        return plan

    def waiting(self) -> list[Plan]:
        return [p for p in self.plans if p.status is Status.WAITING]

    def approve(self, plan_id: str, by: str) -> Plan:
        plan = self._get(plan_id, Status.WAITING)
        plan.status = Status.QUEUED
        plan.notes = [f"approved by {by}"]
        self.queue.append(plan)
        self.journal.add("approved", plan, by=by)
        return plan

    def reject(self, plan_id: str, by: str, why: str = "") -> Plan:
        plan = self._get(plan_id, Status.WAITING)
        plan.status = Status.REJECTED
        plan.notes.append(f"rejected by {by}" + (f": {why}" if why else ""))
        self.journal.add("rejected", plan, by=by, why=why)
        return plan

    # -- running

    def run(self) -> list[Plan]:
        """Run everything in the queue, in the order it was queued."""
        ran = []
        while self.queue:
            ran.append(self._run_plan(self.queue.popleft()))
        return ran

    def _run_plan(self, plan: Plan) -> Plan:
        done: list[tuple[Step, Done]] = []
        for i, step in enumerate(plan.steps):
            receipt = self._attempt(plan, step)
            if receipt is not None:
                done.append((step, receipt))
                continue
            for later in plan.steps[i + 1:]:
                later.outcome = Outcome.SKIPPED
            if step.outcome is Outcome.UNKNOWN:
                plan.notes.append(f"{step.command.describe()}: may or may not have happened, check by hand")
            if any(not r.command.undoable for _, r in done):
                # past the point of no return: what ran stays, and a person finishes it forward
                plan.status = Status.PARTIAL
                self.history.extend(r for _, r in done)
                self.journal.add("partial", plan, stands=[r.command.id for _, r in done])
                return plan
            for s, r in reversed(done):  # compensate, newest first
                r.command.undo(self.shop, r.memo)
                s.outcome = Outcome.UNDONE
                self.journal.add("undone", plan, r.command)
            plan.status = Status.ROLLED_BACK
            self.journal.add("rolled back", plan)
            return plan
        plan.status = Status.DONE
        self.history.extend(r for _, r in done)
        self.journal.add("finished", plan)
        return plan

    def _attempt(self, plan: Plan, step: Step) -> Done | None:
        cmd = step.command
        while True:
            step.attempts += 1
            try:
                receipt = cmd.run(self.shop)
            except Transient as e:
                if cmd.retry_safe and step.attempts <= self.retries:
                    self.journal.add("retrying", plan, cmd, attempt=step.attempts, error=type(e).__name__)
                    continue
                step.outcome, step.error = Outcome.UNKNOWN, f"{type(e).__name__}: {e}"
                self.journal.add("unknown", plan, cmd, attempt=step.attempts, error=type(e).__name__)
                return None
            except Exception as e:  # Permanent, or a bug in a command: either way, it didn't work
                step.outcome = Outcome.FAILED
                step.error = f"{type(e).__name__}: {e}" if isinstance(e, Permanent) else f"{type(e).__name__} (a bug): {e}"
                self.journal.add("failed", plan, cmd, attempt=step.attempts, error=step.error)
                return None
            step.outcome, step.result = Outcome.DONE, receipt.result
            self.journal.add("done", plan, cmd, attempt=step.attempts, **({"result": receipt.result} if isinstance(receipt.result, str) else {}))
            return receipt

    # -- afterwards

    def undo_last(self) -> Command:
        """Undo the most recent step that ran and stayed run. Refuses (and changes nothing) when that step
        can't be undone: an undo stack stops at the first refund, the same way a real one would."""
        if not self.history:
            raise IndexError("nothing to undo")
        receipt = self.history[-1]
        if not receipt.command.undoable:
            raise NotUndoable(f"{receipt.command.describe()} can't be undone; that needs a new command, not an undo")
        self.history.pop()
        receipt.command.undo(self.shop, receipt.memo)
        plan = next(p for p in self.plans if any(c is receipt.command for c in p.commands))
        self.journal.add("undone", plan, receipt.command)
        return receipt.command

    def _get(self, plan_id: str, status: Status) -> Plan:
        plan = next((p for p in self.plans if p.id == plan_id), None)
        if plan is None:
            raise KeyError(plan_id)
        if plan.status is not status:
            raise ValueError(f"plan {plan_id} is {plan.status.value}, not {status.value}")
        return plan
