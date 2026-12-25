"""The tools the agent can call: a small workshop that sells 3D printed toys.

Orders, refunds through a payment gateway, and an outbox. Everything is in memory and deterministic, so
the tests can break it on purpose. None of this knows about states; it's the code you already have.

    ToolError       a tool said no. `Transient` might work if you try again; `Permanent` won't.
    Shop            the workshop. `refund` takes an idempotency key, like real gateways do, so a refund
                    retried after a timeout (or after a restart) moves the money once.
    Toolbox         name -> function, plus which tools are risky enough to need a person's yes
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class ToolError(Exception):
    """A tool couldn't do what it was asked."""


class Transient(ToolError):
    """A timeout, a 503: might work next time."""


class Permanent(ToolError):
    """Declined, no such order: won't work however often you ask."""


@dataclass
class Order:
    id: str
    customer: str
    email: str
    item: str
    price: int          # rupees
    refunded: int = 0


@dataclass
class Shop:
    orders: dict[str, Order] = field(default_factory=dict)
    refunds: list[tuple[str, int]] = field(default_factory=list)   # (order id, amount): money that moved
    outbox: list[tuple[str, str]] = field(default_factory=list)    # (to, text)
    keys: dict[str, int] = field(default_factory=dict)             # idempotency key -> index in refunds
    faults: list[Exception] = field(default_factory=list)          # raised by the next refund calls, in order
    calls: int = 0

    @classmethod
    def sample(cls) -> "Shop":
        shop = cls()
        for o in (Order("LBL-1042", "Asha", "asha@example.com", "marble run, 40 pieces", 1800),
                  Order("LBL-1043", "Ravi", "ravi@example.com", "periodic table tiles", 2400)):
            shop.orders[o.id] = o
        return shop

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        self.calls += 1
        o = self.orders.get(order_id)
        if o is None:
            raise Permanent(f"no order {order_id}")
        return {"id": o.id, "customer": o.customer, "item": o.item, "price": o.price, "refunded": o.refunded}

    def refund(self, order_id: str, amount: int, key: str | None = None) -> str:
        self.calls += 1
        if self.faults:
            raise self.faults.pop(0)
        if key is not None and key in self.keys:
            return f"refund #{self.keys[key] + 1} (already done)"
        o = self.orders.get(order_id)
        if o is None:
            raise Permanent(f"no order {order_id}")
        if amount <= 0 or o.refunded + amount > o.price:
            raise Permanent(f"can't refund {amount} on {order_id}: {o.price - o.refunded} left")
        o.refunded += amount
        self.refunds.append((order_id, amount))
        if key is not None:
            self.keys[key] = len(self.refunds) - 1
        return f"refund #{len(self.refunds)}: {amount} rupees to {o.customer}"

    def send_email(self, to: str, text: str) -> str:
        self.calls += 1
        self.outbox.append((to, text))
        return f"sent to {to}"

    @property
    def refunded(self) -> int:
        return sum(a for _, a in self.refunds)


@dataclass
class Toolbox:
    """What the agent may call, and which calls a person has to say yes to first."""

    functions: dict[str, Callable[..., Any]]
    risky: frozenset[str] = frozenset()

    @classmethod
    def for_shop(cls, shop: Shop) -> "Toolbox":
        return cls({"lookup_order": shop.lookup_order, "refund": shop.refund, "send_email": shop.send_email},
                   risky=frozenset({"refund"}))

    def call(self, name: str, args: dict[str, Any], key: str | None = None) -> Any:
        if name not in self.functions:
            raise Permanent(f"no tool called {name}")
        if name == "refund":
            return self.functions[name](**args, key=key)
        return self.functions[name](**args)
