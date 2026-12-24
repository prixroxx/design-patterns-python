"""The receiver: a small workshop that sells 3D printed toys. Orders, stock, tickets, an outbox and a
payment gateway. Everything here is in memory and deterministic, so the tests can break it on purpose.

None of this knows about commands. It's the kind of code you already have: methods that change things.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field


class ShopError(Exception):
    """Something the workshop said no to, or couldn't do."""


class Transient(ShopError):
    """Might work if you try again: a timeout, a 503. The thing may or may not have happened."""


class Permanent(ShopError):
    """Won't work however often you try: declined, out of stock, no such order."""


class GatewayTimeout(Transient):
    pass


class Declined(Permanent):
    pass


class OutOfStock(Permanent):
    pass


class NotFound(Permanent):
    pass


@dataclass
class Order:
    id: str
    customer: str
    email: str
    sku: str
    price: int  # rupees
    status: str = "delivered"
    refunded: int = 0  # the shop's own books: updated when the gateway says the refund went through


@dataclass(frozen=True)
class Email:
    to: str
    subject: str
    body: str


class Payments:
    """A fake payment gateway. Like real ones, it honours an idempotency key: a second refund with a key
    it has already seen returns the first refund's id and moves no money.

    `fail_next` queues a fault for the next call. With `after=True` the refund goes through and then the
    reply is lost, which is the timeout that matters: the money moved, and the caller doesn't know.
    """

    def __init__(self) -> None:
        self.refunds: list[dict] = []
        self.by_key: dict[str, str] = {}
        self.calls = 0
        self._faults: list[tuple[Exception, bool]] = []

    def fail_next(self, error: Exception, *, after: bool = False) -> None:
        self._faults.append((error, after))

    def refund(self, order_id: str, amount: int, key: str | None = None) -> str:
        self.calls += 1
        error, after = self._faults.pop(0) if self._faults else (None, False)
        if error is not None and not after:
            raise error
        if key is not None and key in self.by_key:
            rid = self.by_key[key]  # seen this key: same answer, no new refund
        else:
            rid = f"rf_{len(self.refunds) + 1:03d}"
            self.refunds.append({"id": rid, "order": order_id, "amount": amount})
            if key is not None:
                self.by_key[key] = rid
        if error is not None:
            raise error  # it happened; the reply didn't make it back
        return rid

    def refunded(self, order_id: str) -> int:
        return sum(r["amount"] for r in self.refunds if r["order"] == order_id)


@dataclass
class Workshop:
    orders: dict[str, Order] = field(default_factory=dict)
    stock: dict[str, int] = field(default_factory=dict)
    payments: Payments = field(default_factory=Payments)
    tickets: dict[str, dict] = field(default_factory=dict)
    outbox: list[Email] = field(default_factory=list)
    reservations: dict[str, tuple[str, int]] = field(default_factory=dict)  # key -> (sku, qty)
    email_faults: list[Exception] = field(default_factory=list)

    def order(self, order_id: str) -> Order:
        try:
            return self.orders[order_id]
        except KeyError:
            raise NotFound(f"no order {order_id}") from None

    def set_status(self, order_id: str, status: str) -> str:
        """Returns the status it replaced."""
        order = self.order(order_id)
        before, order.status = order.status, status
        return before

    def reserve(self, sku: str, qty: int, key: str | None = None) -> None:
        """Takes `qty` off the shelf for an order. With a key, a second call with the same key does nothing."""
        if key is not None and key in self.reservations:
            return
        have = self.stock.get(sku, 0)
        if have < qty:
            raise OutOfStock(f"{sku}: {have} on the shelf, {qty} wanted")
        self.stock[sku] = have - qty
        if key is not None:
            self.reservations[key] = (sku, qty)

    def release(self, sku: str, qty: int, key: str | None = None) -> None:
        if key is not None:
            if key not in self.reservations:
                return
            del self.reservations[key]
        self.stock[sku] = self.stock.get(sku, 0) + qty

    def open_ticket(self, order_id: str, note: str) -> str:
        self.order(order_id)
        tid = f"T-{len(self.tickets) + 1:03d}"
        self.tickets[tid] = {"order": order_id, "note": note, "open": True}
        return tid

    def close_ticket(self, ticket_id: str) -> None:
        self.tickets[ticket_id]["open"] = False

    def refund(self, order_id: str, amount: int, key: str | None = None) -> str:
        """Checks the shop's own books, then asks the gateway. If the gateway's reply is lost, the books
        aren't updated, which is how real shops end up disagreeing with their payment provider."""
        order = self.order(order_id)
        left = order.price - order.refunded
        if amount <= 0 or amount > left:
            raise Declined(f"can't refund ₹{amount} on {order_id}: ₹{left} left to refund")
        rid = self.payments.refund(order_id, amount, key)
        order.refunded += amount
        return rid

    def send_email(self, to: str, subject: str, body: str) -> None:
        if self.email_faults:
            raise self.email_faults.pop(0)
        self.outbox.append(Email(to, subject, body))

    def customers(self) -> set[str]:
        return {o.email for o in self.orders.values()}

    def snapshot(self) -> dict:
        """Everything a test might compare, as plain data."""
        return {
            "status": {k: o.status for k, o in self.orders.items()},
            "books": {k: o.refunded for k, o in self.orders.items()},
            "stock": dict(self.stock),
            "refunds": copy.deepcopy(self.payments.refunds),
            "tickets": copy.deepcopy(self.tickets),
            "outbox": list(self.outbox),
        }


def sample_workshop() -> Workshop:
    """Two orders and a shelf. Meera's puzzle arrived cracked (she asked about it in part 6, and was handed to a
    person; the person said yes). Kabir's gear cube is out of stock, which nobody has noticed yet."""
    return Workshop(
        orders={
            "LBL-1042": Order("LBL-1042", "Meera", "meera@example.in", "shadow-puzzle", 899),
            "LBL-1047": Order("LBL-1047", "Kabir", "kabir@example.in", "gear-cube", 450),
        },
        stock={"shadow-puzzle": 3, "gear-cube": 0},
    )
