"""Where we start: an agent run with a `status` string and an `if` in every method.

This is the shape most agent loops grow into. It works on the happy path, it passed review, and it has
three bugs, each of them a rule about one status that ended up written (or not written) in a method
about something else:

    bug 1  approve() never checks the status. A person cancels a run that's waiting on a refund, then
           someone clicks the approval link from an hour-old Slack message. The refund goes through,
           and the "cancelled" run starts acting again.
    bug 2  `approved` is a flag on the run, not on the action. It's set by the first yes and never
           cleared, so every later risky action sails through without anyone being asked.
    bug 3  the step limit is checked only in the "acting" branch. A model that keeps thinking out loud
           (planning -> planning -> planning) never acts, so it's never stopped: it runs, and bills, for
           as long as it likes.

The tests in tests/test_state.py pin all three down before the refactor, and show states.py doesn't have them.
"""
from __future__ import annotations

from .actions import Finish, Think, ToolCall
from .tools import Toolbox, ToolError, Transient


class AgentRun:
    def __init__(self, goal, planner, tools: Toolbox, max_steps=10, max_retries=2):
        self.goal = goal
        self.planner = planner
        self.tools = tools
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.status = "planning"
        self.history: list[str] = []
        self.pending: ToolCall | None = None
        self.approved = False
        self.steps = 0
        self.retries = 0
        self.outcome: str | None = None
        self.answer: str | None = None

    def step(self):
        if self.status == "planning":
            action = self.planner.next(self.goal, self.history)
            if isinstance(action, Think):
                self.history.append(f"thought: {action.note}")
            elif isinstance(action, Finish):
                self.status, self.outcome, self.answer = "done", "completed", action.answer
            else:
                self.pending = action
                if action.tool in self.tools.risky and not self.approved:   # bug 2: a flag for the run, not this action
                    self.status = "waiting"
                else:
                    self.status = "acting"
        elif self.status == "acting":
            self.steps += 1
            if self.steps > self.max_steps:                                  # bug 3: only counted here
                self.status, self.outcome = "done", "failed"
                return
            try:
                result = self.tools.call(self.pending.tool, self.pending.args)
            except Transient as e:
                self.retries += 1
                if self.retries <= self.max_retries:
                    return
                self.history.append(f"{self.pending.tool} failed: {e}")
            except ToolError as e:
                self.history.append(f"{self.pending.tool} failed: {e}")
            else:
                self.history.append(f"{self.pending.tool}: {result}")
            self.retries = 0
            self.pending = None
            self.status = "planning"
        elif self.status == "waiting":
            pass

    def approve(self):
        self.approved = True                                                 # bug 1: whatever the status is
        self.status = "acting"

    def reject(self, reason):
        if self.status == "waiting":
            self.history.append(f"a person said no to {self.pending.tool}: {reason}")
            self.pending = None
            self.status = "planning"

    def cancel(self, reason="cancelled"):
        if self.status != "done":
            self.status, self.outcome, self.answer = "done", "cancelled", reason

    def run(self, limit=1000):
        """Step until the run waits for a person or ends. `limit` is only here so a test can't hang."""
        n = 0
        while self.status not in ("waiting", "done") and n < limit:
            self.step()
            n += 1
        return self.status
