"""An end-to-end run: the shop's requests, built step by step, then the same jobs through before.py.

    python -m builder.demo

1. a support agent turn: a preset, the conversation, a forced tool, then the follow-up turn
2. the order-issue extractor: a JSON-schema preset
3. what build() refuses, all at once
4. a retrieval prompt built to a token budget
5. the same three jobs through before.py, and its four bugs
"""
from __future__ import annotations

from . import before
from .builder import InvalidRequest, RequestBuilder
from .presets import ORDER_ISSUE, extract_json, summarise, support_agent
from .prompt import PromptBuilder
from .provider import BadRequest, Client, FakeClock, GaveUp, Provider
from .request import Tool

ORDERS = {"48213": "shipped on 22 December and arrives on 27 December (one toy elephant on wheels)"}

QUESTION = "Where is my order #48213? It was meant to come before Christmas."

EMAIL = ("Hi, order #48213 arrived today but the elephant's trunk is cracked. "
         "Could you send a replacement? My son loves it. asha@example.com")

CONVERSATION = ("Asha asked where order #48213 was. The agent looked it up: shipped on 22 December, "
                "arriving on 27 December. Asha thanked us and asked about gift wrapping, which we don't offer yet.")

SOURCES = [  # what retrieval found for the question, with its scores
    ("shipping#1", "Orders leave the workshop within two working days. Delivery in India takes three to six days.", 0.82),
    ("shipping#2", "Every order gets a tracking link by email. The link works once the courier has scanned the parcel.", 0.71),
    ("holidays#1", "The workshop is closed from 25 December to 1 January. Orders placed then leave on 2 January.", 0.64),
    ("returns#3", "Refunds go back to the card you paid with within five working days.", 0.18),
]

EXAMPLES = [
    ("Has my order shipped?", "Let me look it up. [calls lookup_order]"),
    ("Do you deliver to Pune?", "Yes. Delivery in India takes three to six days [1]."),
    ("Can I change the colour after ordering?", "If it hasn't been printed yet, yes. I'll pass this to the workshop."),
]


def look_up(order_id: str) -> str:
    return ORDERS.get(order_id, "was not found")


def agent_turn(client: Client, question: str = QUESTION) -> tuple:
    """Two turns: the first must look the order up; the second answers from what the tool said."""
    base = support_agent(user_id="u_asha").user(question)
    first = base.copy().force_tool("lookup_order").build()
    reply = client.send(first)
    second = (base.copy()
              .assistant(f"[calls {reply.tool}({reply.args()})]")
              .tool_result(reply.tool, look_up(reply.args()["order_id"]))
              .no_tools()
              .build())
    return first, reply, second, client.send(second)


def retrieval_prompt(budget: int = 190):
    b = (PromptBuilder(keep_sources=1)
         .role("You are the support assistant for Layer by Layer, a shop that sells 3D-printed toys.")
         .rule("Answer only from the sources, and cite them like [1].")
         .rule("If the sources don't say, say you don't know and offer to pass the question on.")
         .question("Will my order come before Christmas if I order today?"))
    for ref, text, score in SOURCES:
        b.source(ref, text, score)
    for q, a in EXAMPLES:
        b.example(q, a)
    return b.budget(budget).build()


def impossible() -> RequestBuilder:
    """Five problems, and no single line that looks wrong."""
    gift = Tool("gift_wrap", "Add gift wrapping to an order.")
    return (RequestBuilder("tiny")
            .system("You are the support assistant.")
            .user("Can you gift-wrap order #48213?")
            .tool(gift)
            .force_tool("gift_wrapping")
            .json_output(ORDER_ISSUE, name="order_issue")
            .max_tokens(1500))


def run() -> None:
    clock = FakeClock()
    provider = Provider(clock)
    client = Client(provider)

    print("== 1. a support agent turn, built step by step")
    first, reply, second, answer = agent_turn(client)
    print(f"turn 1:  {first.summary()}")
    print(f"  reply: {reply.kind} {reply.tool}({reply.args()})")
    print(f"turn 2:  {second.summary()}")
    print(f"  reply: {answer.text}")
    print(f"  tags:  {dict(first.metadata)} (on these two requests only)")

    print("\n== 2. the order-issue extractor, from a preset")
    t0 = clock.now()
    req = extract_json(ORDER_ISSUE, name="order_issue").user(EMAIL).build()
    got = client.send(req)
    print(f"request: {req.summary()}")
    print(f"  reply: {got.json()}   took {clock.now() - t0:.2f}s")
    nightly = summarise().user(CONVERSATION).build()
    print(f"nightly: {nightly.summary()}")
    print(f"  reply: {client.send(nightly).text}")
    print(f"  tags:  {dict(nightly.metadata)}")

    print("\n== 3. what build() refuses, before anything is sent")
    try:
        impossible().build()
    except InvalidRequest as e:
        print(e)
    print(f"  provider saw: {len(provider.received)} requests so far, refused {len(provider.refused)}")

    p = retrieval_prompt()
    print(f"\n== 4. a retrieval prompt, built to fit {p.budget} tokens")
    for what, n in p.log:
        print(f"  {n:4d} tokens  {what}")
    print(f"  kept: {', '.join(s.ref for s in p.sources)} and {p.examples} example(s)")
    req = (RequestBuilder("small").prompt(p).max_tokens(200).temperature(0.2).build())
    print(f"  request: {req.summary()}")

    print("\n== 5. the same jobs through before.py")
    provider = Provider(FakeClock())
    agent = before.support_agent(QUESTION, "u_asha")
    nightly = before.summarise(CONVERSATION)
    print(f"bug 1: the nightly summary is tagged {nightly.metadata}")
    ex = before.extract_order(EMAIL)
    try:
        before.send(provider, ex)
    except GaveUp as e:
        print(f"bug 2: extract_order meant retries=3, timeout=30; got timeout={ex.timeout}, retries={ex.retries}")
        print(f"       {e} (the reply takes {provider.latency(ex.to_payload()):.2f}s)")
    sent = agent.to_payload()
    r = before.send(provider, agent)
    print(f"bug 3: support_agent asked for 'lookup_order'; tool_choice sent: {sent.get('tool_choice')}")
    print(f"       reply: {r.text}")
    try:
        before.send(provider, nightly)
    except BadRequest as e:
        print(f"bug 4: summarise() built fine and failed at send time: {e}")

if __name__ == "__main__":
    run()
