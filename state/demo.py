"""An end-to-end run: five stories through the state machine, then the same stories through before.py.

    1. a refund with a yes, and a gateway that times out once on the way
    2. a no, then a smaller refund, then a yes
    3. a cancel, then a late yes from an old link
    4. two refunds, one yes
    5. a planner that keeps thinking out loud
    and a restart in the middle of story 1, from a JSON snapshot

Run it:  python -m state.demo
"""
from __future__ import annotations

import json

from . import before
from .actions import Finish, FromHistory, ToolCall, thinker
from .agent import AgentRun
from .states import IllegalTransition
from .tools import Shop, Toolbox, Transient

GOAL = "LBL-1042 arrived with a cracked track. Refund it and let Asha know."
HALF = "the track is replaceable: refund half"


def _did(history, tool):
    return any(h.startswith(f"{tool}: ") for h in history)


def refund_rules(goal, history):
    """The support agent's plan, worked out from the history each time, as a model would."""
    if not _did(history, "lookup_order"):
        return ToolCall("a1", "lookup_order", {"order_id": "LBL-1042"})
    said_no = any(h.startswith("a person said no to refund") for h in history)
    if not _did(history, "refund"):
        if said_no:
            return ToolCall("a3", "refund", {"order_id": "LBL-1042", "amount": 900})
        return ToolCall("a2", "refund", {"order_id": "LBL-1042", "amount": 1800})
    if not _did(history, "send_email"):
        amount = 900 if said_no else 1800
        return ToolCall("a4", "send_email", {"to": "asha@example.com",
                                             "text": f"Sorry about the track. We've refunded {amount} rupees."})
    return Finish("refunded and told Asha")


def two_refund_rules(goal, history):
    """A planner that has decided both of the customer's orders need refunding. One of them doesn't."""
    if not any(h.startswith("refund: ") and "Asha" in h for h in history):
        return ToolCall("r1", "refund", {"order_id": "LBL-1042", "amount": 1800})
    if any(h.startswith("a person said no to refund(order_id='LBL-1043'") for h in history):
        return Finish("refunded LBL-1042 and left LBL-1043 alone")
    if not any(h.startswith("refund: ") and "Ravi" in h for h in history):
        return ToolCall("r2", "refund", {"order_id": "LBL-1043", "amount": 2400})
    return Finish("refunded both")


def world(timeout_once=False):
    shop = Shop.sample()
    if timeout_once:
        shop.faults.append(Transient("gateway timed out after 10s"))
    return shop, Toolbox.for_shop(shop)


def new_run(shop_tools, rules=refund_rules, **kw):
    shop, tools = shop_tools
    return AgentRun(GOAL, FromHistory(rules), tools, **kw), shop


def old_run(shop_tools, rules=refund_rules, **kw):
    shop, tools = shop_tools
    return before.AgentRun(GOAL, FromHistory(rules), tools, **kw), shop


# ------------------------------------------------------------------ the stories, as functions the tests use too

def story_yes():
    run, shop = new_run(world(timeout_once=True))
    run.run()
    asked = run.waiting_on
    run.approve(asked.id)
    run.run()
    return run, shop, asked


def story_no_then_yes():
    run, shop = new_run(world())
    run.run()
    first = run.waiting_on
    run.reject(first.id, HALF)
    run.run()
    second = run.waiting_on
    run.approve(second.id)
    run.run()
    return run, shop, first, second


def story_late_yes():
    run, shop = new_run(world())
    run.run()
    asked = run.waiting_on
    run.cancel("Asha says a replacement track is fine")
    try:
        run.approve(asked.id)       # the link in an hour-old message
        refused = None
    except IllegalTransition as e:
        refused = str(e)
    return run, shop, refused


def story_late_yes_before():
    run, shop = old_run(world())
    run.run()
    run.cancel("Asha says a replacement track is fine")
    run.approve()
    run.run()
    return run, shop


def story_two_refunds():
    run, shop = new_run(world(), two_refund_rules)
    asked = []
    run.run()
    while run.waiting_on:
        asked.append(run.waiting_on.id)
        if len(asked) == 1:
            run.approve(run.waiting_on.id)
        else:
            run.reject(run.waiting_on.id, "Ravi's order is fine; that was the wrong order")
        run.run()
    return run, shop, asked


def story_two_refunds_before():
    run, shop = old_run(world(), two_refund_rules)
    asked = 0
    run.run()
    while run.status == "waiting":
        asked += 1
        run.approve()
        run.run()
    return run, shop, asked


def story_thinker(n=50):
    shop, tools = world()
    planner = thinker(n)
    run = AgentRun("Is LBL-1043 eligible for a refund?", planner, tools, max_steps=8)
    run.run()
    return run, planner


def story_thinker_before(n=50):
    shop, tools = world()
    planner = thinker(n)
    run = before.AgentRun("Is LBL-1043 eligible for a refund?", planner, tools, max_steps=8)
    run.run()
    return run, planner


def story_restart():
    shop, tools = world()
    run = AgentRun(GOAL, FromHistory(refund_rules), tools, id="run-7")
    run.run()
    saved = json.dumps(run.snapshot())   # to a database row; then the process restarts
    del run
    again = AgentRun.restore(json.loads(saved), FromHistory(refund_rules), Toolbox.for_shop(shop))
    asked = again.waiting_on
    again.approve(asked.id)
    again.run()
    return again, shop, saved


# ------------------------------------------------------------------ printing

def _show(run, shop):
    for t in run.transitions:
        print("   " + t.show())
    print(f"   outcome: {run.outcome} ({run.answer}); steps {run.steps}; "
          f"money refunded {shop.refunded} rupees; emails {len(shop.outbox)}")


def run():
    print("State: one agent run, four states\n")

    print("1. A refund with a yes (and a gateway timeout on the way)")
    r, shop, asked = story_yes()
    print(f"   waited on {asked.id} {asked.show()}, a person said yes")
    _show(r, shop)

    print("\n2. A no, then a smaller refund, then a yes")
    r, shop, first, second = story_no_then_yes()
    print(f"   said no to {first.id} ({HALF}), then yes to {second.id} {second.show()}")
    _show(r, shop)

    print("\n3. A cancel, then a late yes from an old link")
    r, shop, refused = story_late_yes()
    print(f"   approve refused: {refused}")
    _show(r, shop)
    b, bshop = story_late_yes_before()
    print(f"   before.py, same story: status {b.status}, outcome {b.outcome}, money refunded {bshop.refunded} rupees")

    print("\n4. Two refunds, one yes")
    r, shop, asked = story_two_refunds()
    print(f"   asked about {', '.join(asked)}: yes to the first, no to the second")
    _show(r, shop)
    b, bshop, n = story_two_refunds_before()
    print(f"   before.py, same story: asked {n} time, money refunded {bshop.refunded} rupees "
          f"({', '.join(f'{o} {a}' for o, a in bshop.refunds)})")

    print("\n5. A planner that keeps thinking out loud (max_steps=8)")
    r, planner = story_thinker()
    print(f"   outcome: {r.outcome} ({r.answer}); planner called {planner.calls} times")
    b, bplanner = story_thinker_before()
    print(f"   before.py, same planner: outcome {b.outcome} ({b.answer}); planner called {bplanner.calls} times")

    print("\nAnd a restart while story 1 waits for its yes")
    r, shop, saved = story_restart()
    print(f"   saved {len(saved)} bytes of JSON; the state part: {json.dumps(json.loads(saved)['state'])}")
    print(f"   restored in a new process, approved, finished: {r.outcome}, path {' -> '.join(r.path())}")


if __name__ == "__main__":
    run()
