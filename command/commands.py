"""Command, the six tools as commands, and turning a model's tool call into one.

A command here is a frozen dataclass: the request, as data. Its fields are the tool's arguments, plus an
`id` that doubles as the idempotency key. Running it returns a `Done` receipt holding the result and
whatever `undo` will need (a memento), so the command itself never changes and can be logged, queued,
sent over the wire, compared in a test, or rebuilt from the log.

Three class-level facts drive everything the runner does with a command:

    reads_only   changes nothing, so needs no approval and no undo
    undoable     has an undo. A refund or an email doesn't: money that left and mail that went stay gone
    retry_safe   running it again after a timeout can't do it twice (it's idempotent, or the receiver
                 honours its key). Only these get retried. For the rest, a timeout means "we don't know"
"""
from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass, field
from typing import Any, ClassVar

from .shop import Workshop

_ids = itertools.count(1)


def new_id() -> str:
    return f"c{next(_ids):04d}"


class NotUndoable(Exception):
    pass


class BadToolCall(ValueError):
    """The model asked for something that isn't a valid command. Nothing ran."""


@dataclass(frozen=True)
class Done:
    """The receipt: which command ran, what it returned, and what undo needs."""

    command: Command
    result: Any = None
    memo: dict = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Command:
    """A request as an object. Subclasses add the tool's arguments as fields and write execute (and undo)."""

    tool: ClassVar[str] = "command"
    reads_only: ClassVar[bool] = False
    undoable: ClassVar[bool] = True
    retry_safe: ClassVar[bool] = False

    id: str = field(default_factory=new_id, compare=False)

    def run(self, shop: Workshop) -> Done:
        result, memo = self.execute(shop)
        return Done(self, result, memo)

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        raise NotImplementedError

    def undo(self, shop: Workshop, memo: dict) -> None:
        raise NotUndoable(f"{self.describe()} can't be undone")

    def describe(self) -> str:
        return f"{self.tool}({', '.join(f'{k}={v!r}' for k, v in self.args().items())})"

    def args(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "id"}

    def to_record(self) -> dict:
        return {"tool": self.tool, "id": self.id, "args": self.args()}


@dataclass(frozen=True)
class LookupOrder(Command):
    """Look up an order: customer, email, item, price and status."""

    tool: ClassVar[str] = "lookup_order"
    reads_only: ClassVar[bool] = True
    retry_safe: ClassVar[bool] = True

    order_id: str

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        o = shop.order(self.order_id)
        return {"customer": o.customer, "email": o.email, "sku": o.sku, "price": o.price, "status": o.status}, {}

    def undo(self, shop: Workshop, memo: dict) -> None:
        pass  # nothing to take back

    def describe(self) -> str:
        return f"look up {self.order_id}"


@dataclass(frozen=True)
class SetStatus(Command):
    """Set an order's status, for example 'replacing' or 'refunded'."""

    tool: ClassVar[str] = "set_status"
    retry_safe: ClassVar[bool] = True  # setting the same status twice is the same as once

    order_id: str
    status: str

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        before = shop.set_status(self.order_id, self.status)
        return None, {"before": before}

    def undo(self, shop: Workshop, memo: dict) -> None:
        shop.set_status(self.order_id, memo["before"])

    def describe(self) -> str:
        return f"mark {self.order_id} {self.status!r}"


@dataclass(frozen=True)
class ReserveStock(Command):
    """Take items off the shelf for an order."""

    tool: ClassVar[str] = "reserve_stock"
    retry_safe: ClassVar[bool] = True  # the workshop honours the key

    sku: str
    qty: int = 1

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        shop.reserve(self.sku, self.qty, key=self.id)
        return None, {}

    def undo(self, shop: Workshop, memo: dict) -> None:
        shop.release(self.sku, self.qty, key=self.id)

    def describe(self) -> str:
        return f"reserve {self.qty} x {self.sku}"


@dataclass(frozen=True)
class OpenTicket(Command):
    """Open a ticket for a person in the workshop to follow up."""

    tool: ClassVar[str] = "open_ticket"

    order_id: str
    note: str

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        tid = shop.open_ticket(self.order_id, self.note)
        return tid, {"ticket": tid}

    def undo(self, shop: Workshop, memo: dict) -> None:
        shop.close_ticket(memo["ticket"])

    def describe(self) -> str:
        return f"open a ticket on {self.order_id}"


@dataclass(frozen=True)
class Refund(Command):
    """Refund part or all of an order, in rupees."""

    tool: ClassVar[str] = "refund"
    undoable: ClassVar[bool] = False  # money that left doesn't come back on undo; that's a new charge
    retry_safe: ClassVar[bool] = True  # the gateway honours the key, so a retry can't pay twice

    order_id: str
    amount: int  # rupees

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        return shop.refund(self.order_id, self.amount, key=self.id), {}

    def describe(self) -> str:
        return f"refund ₹{self.amount} on {self.order_id}"


@dataclass(frozen=True)
class SendEmail(Command):
    """Email a customer."""

    tool: ClassVar[str] = "send_email"
    undoable: ClassVar[bool] = False  # there is no unsend
    retry_safe: ClassVar[bool] = False  # a timed-out send may have gone: retrying could send it twice

    to: str
    subject: str
    body: str

    def execute(self, shop: Workshop) -> tuple[Any, dict]:
        shop.send_email(self.to, self.subject, self.body)
        return None, {}

    def describe(self) -> str:
        return f"email {self.to}"


TOOLS: dict[str, type[Command]] = {cls.tool: cls for cls in (LookupOrder, SetStatus, ReserveStock, OpenTicket, Refund, SendEmail)}

_JSON_TYPES = {str: "string", int: "integer"}


def _fields(cls: type[Command]) -> list[tuple[dataclasses.Field, type]]:
    """A tool's arguments: every field but `id`, with its type (annotations are strings here)."""
    hints = {"str": str, "int": int}
    out = []
    for f in dataclasses.fields(cls):
        if f.name == "id":
            continue
        out.append((f, hints[f.type] if isinstance(f.type, str) else f.type))
    return out


def tool_schemas() -> list[dict]:
    """The tool definitions you'd send to a model, written by nobody: they come from the command classes."""
    out = []
    for name, cls in TOOLS.items():
        props, required = {}, []
        for f, typ in _fields(cls):
            props[f.name] = {"type": _JSON_TYPES[typ]}
            if f.default is dataclasses.MISSING:
                required.append(f.name)
        out.append({"name": name, "description": cls.__doc__.strip(), "parameters": {"type": "object", "properties": props, "required": required}})
    return out


def from_tool_call(call: dict) -> Command:
    """A model's tool call, {"name": ..., "arguments": {...} or a JSON string}, as a command.

    The model's output is untrusted input, so this checks the tool exists, every argument is known, every
    required one is there, and each has the right type. A bad call raises BadToolCall and nothing runs.
    """
    name = call.get("name")
    if name not in TOOLS:
        raise BadToolCall(f"unknown tool {name!r}; known: {sorted(TOOLS)}")
    raw = call.get("arguments", {})
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e:
        raise BadToolCall(f"{name}: arguments aren't a JSON object ({e})") from None
    if not isinstance(args, dict):
        raise BadToolCall(f"{name}: arguments aren't a JSON object (got {type(args).__name__})")
    cls = TOOLS[name]
    fields = dict((f.name, (f, typ)) for f, typ in _fields(cls))
    extra = set(args) - set(fields)
    if extra:
        raise BadToolCall(f"{name}: unknown arguments {sorted(extra)}")
    for key, (f, typ) in fields.items():
        if key not in args:
            if f.default is dataclasses.MISSING:
                raise BadToolCall(f"{name}: missing argument {key!r}")
            continue
        v = args[key]
        if type(v) is not typ:  # `type is`, not isinstance: True is an int to isinstance
            raise BadToolCall(f"{name}: {key} should be {_JSON_TYPES[typ]}, got {type(v).__name__} {v!r}")
    kw = {"id": call["id"]} if isinstance(call.get("id"), str) else {}
    return cls(**args, **kw)


def from_record(record: dict) -> Command:
    """The inverse of Command.to_record, so a command can be rebuilt from the journal, id and all."""
    return from_tool_call({"name": record["tool"], "arguments": record["args"], "id": record["id"]})
