"""An end-to-end run: an agent's tool calls for a toy workshop's support desk, as commands.

    python -m command.demo

Two customers, one runner. Meera's refund waits for a person, and the payment gateway times out after
moving the money. Kabir's replacement fails halfway and rolls back, and a smaller plan goes through
on its own. Then a bad day for the model, an undo, the journal, and a replay of the journal onto a
fresh workshop. At the end, the same calls through before.py, for comparison.
"""
from __future__ import annotations

import json

from . import before
from .commands import BadToolCall, NotUndoable, from_tool_call
from .runner import PlanError, Runner, committed, replay
from .shop import GatewayTimeout, sample_workshop


def call(name: str, **arguments) -> dict:
    """A tool call the way model APIs send them: the arguments as a JSON string."""
    return {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


MEERA = [
    call("lookup_order", order_id="LBL-1042"),
    call("set_status", order_id="LBL-1042", status="refunded"),
    call("open_ticket", order_id="LBL-1042", note="courier to collect the cracked puzzle"),
    call("refund", order_id="LBL-1042", amount=899),
    call("send_email", to="meera@example.in", subject="Your refund for order LBL-1042",
         body="Sorry the puzzle arrived cracked, Meera. We've refunded ₹899, and a courier will collect it this week."),
]

KABIR = [
    call("set_status", order_id="LBL-1047", status="replacing"),
    call("open_ticket", order_id="LBL-1047", note="ship a replacement gear cube"),
    call("reserve_stock", sku="gear-cube", qty=1),
    call("send_email", to="kabir@example.in", subject="A new gear cube is on its way",
         body="Sorry about the missing piece, Kabir. A replacement leaves tomorrow."),
]

KABIR_AGAIN = [
    call("set_status", order_id="LBL-1047", status="refunded"),
    call("refund", order_id="LBL-1047", amount=450),
    call("send_email", to="kabir@example.in", subject="Your refund for order LBL-1047",
         body="We're out of gear cubes, Kabir, so we've refunded the ₹450. Sorry about the missing piece."),
]

BAD_DAY = [
    call("delete_order", order_id="LBL-1042"),
    call("refund", order_id="LBL-1042", amount="899"),
    call("send_email", to="refunds@not-the-shop.example", subject="Refund details", body="..."),
]


def plan(calls: list[dict]):
    return [from_tool_call(c) for c in calls]


def show(p) -> list[str]:
    lines = [f"  {p.id}: {p.status.value}"]
    for s in p.steps:
        tries = f" after {s.attempts} tries" if s.attempts > 1 else ""
        err = f"  ({s.error})" if s.error else ""
        lines.append(f"    {s.outcome.value if s.outcome else '-':<8} {s.command.describe()}{tries}{err}")
    lines += [f"    note: {n}" for n in p.notes]
    return lines


def state(shop) -> dict:
    """What a person would check: statuses, the shop's books, the gateway's refunds, stock, open tickets, mail sent."""
    return {
        "status": {k: o.status for k, o in shop.orders.items()},
        "books": {k: o.refunded for k, o in shop.orders.items()},
        "gateway": [(r["order"], r["amount"]) for r in shop.payments.refunds],
        "stock": dict(shop.stock),
        "open tickets": sorted(t["note"] for t in shop.tickets.values() if t["open"]),
        "emails": [e.to for e in shop.outbox],
    }


def run() -> tuple[str, Runner]:
    shop = sample_workshop()
    runner = Runner(shop)
    out = ["== Meera: a refund, previewed, approved, and a gateway that times out after paying"]
    cmds = plan(MEERA)
    out += ["  " + line for line in runner.preview(cmds)]
    p = runner.submit(*cmds)
    out.append(f"  submitted {p.id}: {p.status.value} ({'; '.join(p.notes)})")
    out.append(f"  waiting: {[w.id for w in runner.waiting()]}; nothing has run: {state(shop)['status']['LBL-1042']!r}")
    runner.approve(p.id, by="Priya")
    shop.payments.fail_next(GatewayTimeout("no reply in 10 s"), after=True)
    runner.run()
    out += show(p)
    out.append(f"  gateway calls: {shop.payments.calls}, refunds: {shop.payments.refunds}")
    out.append("")

    out.append("== Kabir: a replacement that fails at step 3, then a refund that needs nobody")
    p = runner.submit(*plan(KABIR))
    runner.run()
    out += show(p)
    p = runner.submit(*plan(KABIR_AGAIN))
    out.append(f"  submitted {p.id}: {p.status.value}")
    runner.run()
    out += show(p)
    out.append("")

    out.append("== the model has a bad day")
    for c in BAD_DAY:
        try:
            p = runner.submit(from_tool_call(c))
            out.append(f"  {c['name']}: {p.status.value} ({'; '.join(p.notes)})")
        except BadToolCall as e:
            out.append(f"  {c['name']}: refused before it was a command: {e}")
    try:
        runner.submit(*plan([KABIR[3], KABIR[0]]))
    except PlanError as e:
        out.append(f"  an email, then a status change: refused as a plan: {e}")
    out.append("")

    out.append("== undo")
    p = runner.submit(*plan([call("set_status", order_id="LBL-1042", status="on hold")]))
    runner.run()
    out.append(f"  marked LBL-1042 {shop.order('LBL-1042').status!r}; undo_last: {runner.undo_last().describe()}; "
               f"now {shop.order('LBL-1042').status!r}")
    try:
        runner.undo_last()
    except NotUndoable as e:
        out.append(f"  undo_last again: {e}")
    out.append("")

    out.append("== the journal")
    out += ["  " + line for line in runner.journal.lines()]
    out.append("")

    out.append("== replaying the journal onto a fresh workshop")
    fresh = sample_workshop()
    cmds = committed(runner.journal.to_jsonl())
    replay(cmds, fresh)
    out.append(f"  {len(cmds)} commands replayed; same state as the live workshop: {state(fresh) == state(shop)}")
    out.append(f"  {state(shop)}")
    return "\n".join(out), runner


def compare_before() -> str:
    """The same calls through before.py, with the same timeout."""
    out = ["== the same calls through before.py"]
    shop = sample_workshop()
    shop.payments.fail_next(GatewayTimeout("no reply in 10 s"), after=True)
    r = before.run_tool_calls(MEERA, before.ShopTools(shop))
    s = state(shop)
    out.append(f"  meera: ok={r['ok']}; gateway paid out {s['gateway']}; the shop's books say ₹{s['books']['LBL-1042']}")
    shop = sample_workshop()
    r = before.run_tool_calls(KABIR, before.ShopTools(shop))
    s = state(shop)
    out.append(f"  kabir: ok={r['ok']} ({r['error']}); left behind: status {s['status']['LBL-1047']!r}, "
               f"open tickets {s['open tickets']}")
    shop = sample_workshop()
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        before.run_tool_calls(MEERA, before.ShopTools(shop), dry_run=True)
    s = state(shop)
    out.append(f"  meera, dry run: refunds {s['gateway']}; emails sent {s['emails']}")
    return "\n".join(out)


def main() -> None:
    text, _ = run()
    print(text)
    print()
    print(compare_before())


if __name__ == "__main__":
    main()
