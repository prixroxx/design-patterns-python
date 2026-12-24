"""An end-to-end run: the shop's support bot, a facade in front and a proxy behind.

    python -m facade_proxy.demo

Startup, a first question (the proxy loads the model), a question with no answer in the docs
(the facade skips the model), a burst of eight questions (the proxy keeps under the provider's
limit), then the same burst through before.py.
"""
from __future__ import annotations

from . import before
from .facade import RagService, build
from .parts import Doc
from .provider import FakeClock, HostedModel, Overloaded, Provider
from .proxy import ModelProxy, RateLimited, TokenBucket

DOCS = [
    Doc("returns", "layerbylayer", "Returns",
        "You can return any toy within 30 days of delivery. Cracked or broken pieces are replaced free, "
        "send us a photo first. Refunds go back to the card you paid with within five working days."),
    Doc("shipping", "layerbylayer", "Shipping",
        "Orders leave the workshop within two working days. Delivery in India takes three to six days. "
        "Every order gets a tracking link by email."),
    Doc("materials", "layerbylayer", "Materials",
        "All toys are printed in PLA, a plant-based plastic. Small pieces are a choking hazard for children under three."),
    # another shop on the same platform, in the same store: the tenant filter is all that keeps it out
    Doc("bb-returns", "brightbricks", "Returns",
        "Bright Bricks accepts returns within 14 days. A restocking fee of 15 percent applies to opened sets."),
]

TENANT = "layerbylayer"

BURST = [
    "How long does delivery in India take?",
    "When will my refund arrive?",
    "Is PLA safe for small children?",
    "Can I return a cracked toy?",
    "Do orders get a tracking link?",
    "How soon do orders leave the workshop?",
    "What plastic are the toys made of?",
    "How many days do I have to return a toy?",
]


def make(clock: FakeClock | None = None, *, rate: float = 2, burst: int = 3, on_limit: str = "wait"):
    """The app as it's wired in production: a provider, a proxy for its model, a facade in front."""
    clock = clock or FakeClock()
    provider = Provider(clock)
    proxy = ModelProxy(lambda: HostedModel(provider), clock=clock,
                       limiter=TokenBucket(rate=rate, burst=burst, clock=clock), on_limit=on_limit)
    service = build(proxy, clock=clock, docs=DOCS)
    return service, proxy, provider


def run_burst(service: RagService, provider: Provider, questions=BURST) -> list[dict]:
    """Eight customers ask at the same moment. Returns, per question, when it reached the provider and how long it waited."""
    asked = service.clock.now()
    rows = []
    for q in questions:
        before_wait = service.model.waited
        a = service.ask(q, tenant=TENANT)
        rows.append({"question": q, "answer": a, "asked": asked, "sent": provider.served[-1] if a.model_called else None,
                     "waited": service.model.waited - before_wait})
    return rows


def run() -> str:
    service, proxy, provider = make()
    clock = service.clock
    out = [f"started: {len(service.store.rows)} chunks stored, model loaded: {proxy.loaded}, "
           f"provider sessions: {provider.sessions}, clock {clock.now():.2f}s", ""]

    a = service.ask("When do I get my refund?", tenant=TENANT)
    out += ["asha: When do I get my refund?", f"  bot: {a.text}", f"  sources: {a.sources}   took {a.seconds:.2f}s "
            f"(model loaded on this call: sessions {provider.sessions})", ""]
    a = service.ask("When do I get my refund?", tenant=TENANT)
    out += [f"asha, again: took {a.seconds:.2f}s, sessions still {provider.sessions}", ""]

    a = service.ask("Do you sell telescopes?", tenant=TENANT)
    out += ["kabir: Do you sell telescopes?", f"  bot: {a.text}", f"  model called: {a.model_called}", ""]

    clock.sleep(5)  # a quiet spell: the bucket fills up again
    out.append("eight customers at once:")
    for r in run_burst(service, provider):
        sent = f"sent at +{r['sent'] - r['asked']:.2f}s" if r["sent"] is not None else "not sent      "
        out.append(f"  {sent}  waited {r['waited']:.2f}s  {r['question']:<42} {r['answer'].sources}")
    out += [f"provider: busiest second had {provider.busiest_second()} requests (limit {provider.max_per_second}), "
            f"refused {provider.refused}", ""]

    strict, sproxy, _ = make(on_limit="raise")
    try:
        for q in BURST:
            strict.ask(q, tenant=TENANT)
    except RateLimited as e:
        out += [f"same burst, proxy set to raise: {sproxy.calls} sent, then {e}", ""]

    out.append("== the same app before the refactor (before.py)")
    clock2 = FakeClock()
    provider2 = Provider(clock2)
    app = before.SupportApp(provider2, DOCS)
    out.append(f"started: sessions {provider2.sessions} before anyone asked anything, clock {clock2.now():.2f}s")
    out.append(f"slack, layerbylayer customer: {app.ask_slack('Is there a restocking fee on returns?', TENANT)}")
    try:
        for i, q in enumerate(BURST, 1):
            app.ask_web(q, TENANT)
        out.append("burst: all sent")
    except Overloaded as e:
        out.append(f"burst: request {i} of {len(BURST)} failed: {e}")
    return "\n".join(out)


def main() -> None:
    print(run())


if __name__ == "__main__":
    main()
