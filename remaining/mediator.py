"""Mediator: objects that work together talk through one object instead of to each other.

Four agents write a short answer together: a planner, a researcher, a writer and a critic. None of
them knows the others exist. Each posts a message of some kind to the room, and the room decides who
gets it, counts the turns, keeps the transcript and stops a loop that won't end.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    sender: str
    kind: str
    text: str


@dataclass(frozen=True)
class Delivery:
    turn: int
    sender: str
    to: str
    kind: str
    text: str


ROUTES = {"task": "planner", "question": "researcher", "notes": "writer", "draft": "critic",
          "review": "writer", "final": "user"}


class Room:
    """The mediator. The routing table, the turn limit and the transcript all live here."""

    def __init__(self, routes: dict[str, str] | None = None, max_turns: int = 12) -> None:
        self.routes = dict(routes or ROUTES)
        self.max_turns = max_turns
        self.members: dict[str, "Member"] = {}
        self.queue: deque[Message] = deque()
        self.transcript: list[Delivery] = []
        self.answer: str | None = None
        self.stopped: str | None = None

    def join(self, *members: "Member") -> "Room":
        for m in members:
            self.members[m.role] = m
            m.room = self
        return self

    def post(self, sender: str, kind: str, text: str) -> None:
        self.queue.append(Message(sender, kind, text))

    def run(self, task: str) -> str:
        """Deliver messages one at a time, in order. A queue, not nested calls: nobody's call stack grows."""
        self.post("user", "task", task)
        while self.queue:
            msg = self.queue.popleft()
            to = self.routes[msg.kind]
            if len(self.transcript) >= self.max_turns:
                self.stopped = f"stopped after {self.max_turns} turns with no final answer"
                self.queue.clear()
                return self.stopped
            self.transcript.append(Delivery(len(self.transcript) + 1, msg.sender, to, msg.kind, msg.text))
            if to == "user":
                self.answer = msg.text
                continue
            self.members[to].receive(msg)
        return self.answer or "no answer"


class Member:
    role = ""

    def __init__(self) -> None:
        self.room: Room | None = None

    def say(self, kind: str, text: str) -> None:
        self.room.post(self.role, kind, text)

    def receive(self, msg: Message) -> None:
        raise NotImplementedError


FACTS = {"pla": "PLA is a plant-based plastic [policy: materials#1]",
         "returns": "toys can be returned within 30 days [policy: returns#1]"}


class Planner(Member):
    role = "planner"

    def receive(self, msg: Message) -> None:
        topic = "pla" if "PLA" in msg.text else "returns"
        self.say("question", f"find the policy on {topic}")


class Researcher(Member):
    role = "researcher"

    def receive(self, msg: Message) -> None:
        topic = msg.text.rsplit(" ", 1)[-1]
        self.say("notes", FACTS[topic])


class Writer(Member):
    role = "writer"

    def __init__(self) -> None:
        super().__init__()
        self.notes = ""
        self.drafts = 0

    def receive(self, msg: Message) -> None:
        if msg.kind == "notes":
            self.notes = msg.text
            self.drafts += 1
            self.say("draft", self.notes.split(" [")[0] + ".")  # first draft drops the citation
        elif msg.text.startswith("approved"):
            self.say("final", msg.text.removeprefix("approved: "))
        else:
            self.drafts += 1
            self.say("draft", self.notes.replace(" [policy: ", " (source: ").replace("]", ")") + ".")


class Critic(Member):
    role = "critic"

    def receive(self, msg: Message) -> None:
        if "(source:" in msg.text:
            self.say("review", f"approved: {msg.text}")
        else:
            self.say("review", "please cite the policy")


class StubbornCritic(Critic):
    """Never satisfied. Without a turn limit, this is an infinite loop."""

    def receive(self, msg: Message) -> None:
        self.say("review", "not quite, try again")


class FactChecker(Member):
    """Added later. Only the room's routes change: drafts go here first, then on to the critic."""

    role = "fact-checker"

    def receive(self, msg: Message) -> None:
        ok = any(f.split(" [")[0] in msg.text for f in FACTS.values())
        self.say("checked", msg.text if ok else msg.text + " (unchecked)")


def team(critic: Critic | None = None) -> Room:
    return Room().join(Planner(), Researcher(), Writer(), critic or Critic())


def team_with_fact_checker() -> Room:
    routes = dict(ROUTES, draft="fact-checker", checked="critic")
    return Room(routes).join(Planner(), Researcher(), Writer(), FactChecker(), Critic())


# ------------------------------------------------------------------ before: everyone holds everyone

class BeforeWriter:
    def __init__(self):
        self.critic = None  # wired up after both exist
        self.drafts = 0

    def write(self, notes):
        self.drafts += 1
        return self.critic.review(notes.split(" [")[0] + ".", notes)

    def revise(self, notes, feedback):
        self.drafts += 1
        return self.critic.review(notes.replace(" [policy: ", " (source: ").replace("]", ")") + ".", notes)


class BeforeCritic:
    def __init__(self, stubborn=False):
        self.writer = None
        self.stubborn = stubborn

    def review(self, draft, notes):
        if "(source:" in draft and not self.stubborn:
            return draft
        return self.writer.revise(notes, "try again")  # calls back into the writer: the stack grows


def before_pair(stubborn: bool = False) -> tuple[BeforeWriter, BeforeCritic]:
    w, c = BeforeWriter(), BeforeCritic(stubborn)
    w.critic, c.writer = c, w
    return w, c
