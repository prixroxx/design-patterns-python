"""The tool-calling loop we start from. It's the one in most agent tutorials, give or take a retry loop.

The model returns tool calls; the loop looks each one up by name and calls it. Every tool takes a
`dry_run` flag, because someone asked for a preview mode. There's a retry loop, because the payment
gateway times out on bad afternoons. It reads fine. There are three bugs in it, and the tests in
tests/test_command.py pin down all three.
"""
from __future__ import annotations

import json

from .shop import GatewayTimeout, ShopError, Workshop


class ShopTools:
    """The tools, as plain methods. Each one has to remember what dry_run means."""

    def __init__(self, shop: Workshop) -> None:
        self.shop = shop

    def lookup_order(self, order_id: str, dry_run: bool = False) -> dict:
        o = self.shop.order(order_id)
        return {"customer": o.customer, "email": o.email, "price": o.price, "status": o.status}

    def set_status(self, order_id: str, status: str, dry_run: bool = False) -> None:
        if dry_run:
            print(f"[dry run] would mark {order_id} {status!r}")
            return
        self.shop.set_status(order_id, status)

    def reserve_stock(self, sku: str, qty: int = 1, dry_run: bool = False) -> None:
        if dry_run:
            print(f"[dry run] would reserve {qty} x {sku}")
            return
        self.shop.reserve(sku, qty)

    def open_ticket(self, order_id: str, note: str, dry_run: bool = False) -> str | None:
        if dry_run:
            print(f"[dry run] would open a ticket on {order_id}")
            return None
        return self.shop.open_ticket(order_id, note)

    def refund(self, order_id: str, amount: int, dry_run: bool = False) -> str | None:
        if dry_run:
            print(f"[dry run] would refund ₹{amount} on {order_id}")
            return None
        return self.shop.refund(order_id, amount)

    def send_email(self, to: str, subject: str, body: str, dry_run: bool = False) -> None:
        if dry_run:
            print(f"[dry run] would email {to}")
        self.shop.send_email(to, subject, body)  # added in a hurry: no return above, so it sends anyway


def run_tool_calls(calls: list[dict], tools: ShopTools, dry_run: bool = False, log: list | None = None) -> dict:
    """calls: [{"name": "refund", "arguments": "{...json...}"}, ...] straight from the model."""
    log = [] if log is None else log
    results = []
    for call in calls:
        fn = getattr(tools, call["name"])
        args = json.loads(call["arguments"])
        for attempt in range(3):
            try:
                result = fn(**args, dry_run=dry_run)
                break
            except GatewayTimeout:
                continue  # the gateway is flaky; try again
            except ShopError as e:
                log.append({"call": call["name"], "error": str(e)})
                return {"ok": False, "error": str(e), "results": results}
        else:
            return {"ok": False, "error": "gave up after 3 tries", "results": results}
        log.append({"call": call["name"], "args": args, "result": result})
        results.append(result)
    return {"ok": True, "results": results}
