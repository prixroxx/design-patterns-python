"""Part 14: the other eight patterns, one short run each.

    python -m remaining.demo                 # all eight
    python -m remaining.demo mediator        # just one (bridge, flyweight, prototype, iterator,
                                             # mediator, memento, visitor, interpreter)
"""
from __future__ import annotations

import copy
import sys
from itertools import islice

from . import bridge, flyweight, interpreter, iterator, mediator, memento, prototype, visitor


def show_bridge() -> None:
    print("== Bridge: two providers x three transports, five classes")
    for p in bridge.MODELS:
        for t in bridge.TRANSPORTS:
            m = bridge.make(p, t)
            print(f"  {m!r:30} {m.complete('Is PLA safe?')}")
    tape: dict = {}
    rec = bridge.Cassette(bridge.HttpTransport(), tape)
    bridge.NimbusChat(rec).complete("Is PLA safe?")
    play = bridge.Cassette(None, tape)
    print(f"  recorded {len(tape)} reply; replay at 0.0: {bridge.NimbusChat(play).complete('Is PLA safe?')}")
    try:
        bridge.NimbusChat(play, temperature=0.7).complete("Is PLA safe?")
    except LookupError as e:
        print(f"  replay at 0.7: {e}")
    old: dict = {}
    bridge.NimbusCassette(old).complete("Is PLA safe?")
    print(f"  the old NimbusCassette at 0.7: {bridge.NimbusCassette(old, temperature=0.7).complete('Is PLA safe?')}")


def show_flyweight() -> None:
    print("== Flyweight: one Token per word, shared by every chunk")
    texts = flyweight.corpus(2000)
    (chunks, vocab), shared = flyweight.measure(lambda: flyweight.index(texts))
    naive, own = flyweight.measure(lambda: flyweight.naive_index(texts))
    occurrences = sum(len(c.tokens) for c in chunks)
    print(f"  {len(chunks)} chunks, {occurrences:,} words, {len(vocab)} distinct tokens")
    print(f"  a token object per word:  {own / 1e6:5.1f} MB")
    print(f"  shared tokens:            {shared / 1e6:5.1f} MB  ({own / shared:.0f} times less)")
    print(f"  'refund' in chunk 0 is 'refund' in chunk 1990: {chunks[0].tokens[1] is chunks[1990].tokens[1]}")
    try:
        chunks[0].tokens[1].vector = (0.0,)
    except AttributeError as e:
        print(f"  changing a shared token: {type(e).__name__}")
    pool = flyweight.SharedButMutable()
    a = [pool.get(w) for w in ("your", "refund")]
    b = [pool.get(w) for w in ("refund", "arrives")]
    before = b[0].vector[0]
    flyweight.normalise_in_place(a)
    print(f"  shared but mutable: normalising doc A changed doc B's 'refund' from {before} to {b[0].vector[0]:.4f}")


def show_prototype() -> None:
    print("== Prototype: one configured agent, copied per conversation")
    client = prototype.Client("acme")
    protos = prototype.Prototypes()
    protos.register("support", prototype.support_agent(client))
    template = protos._protos["support"]
    a = prototype.before_spawn(template, "asha's agent")
    a.remember("asha: order 1042 arrived cracked")
    b = prototype.before_spawn(template, "kabir's agent")
    print(f"  copy.copy: kabir's new agent remembers {b.memory}")
    template.memory.clear()
    try:
        copy.deepcopy(template)
    except TypeError as e:
        print(f"  copy.deepcopy: TypeError: {e}")
    a = protos.spawn("support", name="asha's agent")
    a.remember("asha: order 1042 arrived cracked")
    a.settings["temperature"] = 0.0
    b = protos.spawn("support", name="kabir's agent")
    print(f"  clone(): kabir remembers {b.memory}, temperature {b.settings['temperature']}, same client: {b.client is client}")
    base = prototype.EvalCase("Can I return a cracked toy?", "within 30 days", ("returns",))
    cases = prototype.variants(base)
    print(f"  {len(cases)} eval variants from one case with replace(); the base is unchanged: {base.temperature}, {base.system!r}")


def show_iterator() -> None:
    print("== Iterator: pages fetched only as the loop gets to them")
    api = iterator.DocsAPI()
    first = [d["id"] for d in islice(iterator.iter_docs(api), 4)]
    print(f"  first four docs: {first}, pages fetched: {api.pages_fetched} of 4")
    api = iterator.DocsAPI()
    first = [d["id"] for d in iterator.all_docs(api)[:4]]
    print(f"  the old all_docs()[:4]: pages fetched: {api.pages_fetched} of 4")
    api = iterator.DocsAPI()
    docs = iterator.iter_docs(api)
    count = sum(1 for _ in docs)
    print(f"  one-shot: counted {count} docs, then the same iterator gave {len(list(docs))} more")
    lib = iterator.Library(iterator.DocsAPI())
    print(f"  an iterable instead: {sum(1 for _ in lib)} and {sum(1 for _ in lib)}")
    batches = list(iterator.embed_all(iterator.Library(iterator.DocsAPI())))
    print(f"  embedded in batches of four: {batches[-1][1]} batches for {len(batches)} docs")
    s = iterator.Stream("Refunds go back to the card you paid with within five working days.")
    tokens = s.tokens()
    for i, word in enumerate(tokens):
        if i == 4:
            break
    print(f"  break after five tokens: {s.log}")
    tokens.close()
    print(f"  ...until close(): {s.log[-1]}")
    s = iterator.Stream("Refunds go back to the card you paid with within five working days.")
    print(f"  with closing(): {iterator.first_words(s, 5)} {s.log}")


def show_mediator() -> None:
    print("== Mediator: four agents, one room, nobody knows anybody")
    room = mediator.team()
    answer = room.run("Is PLA safe for small children?")
    for d in room.transcript:
        print(f"  {d.turn:2}  {d.sender:>10} -> {d.to:<10} {d.kind:8} {d.text}")
    print(f"  answer: {answer}")
    room = mediator.team(mediator.StubbornCritic())
    print(f"  with a critic who is never happy: {room.run('Is PLA safe for small children?')}")
    room = mediator.team_with_fact_checker()
    room.run("Is PLA safe for small children?")
    print(f"  with a fact-checker added (one route changed), {len(room.transcript)} turns:")
    print(f"    {' -> '.join(d.to for d in room.transcript)}")
    w, _ = mediator.before_pair(stubborn=True)
    try:
        w.write(mediator.FACTS["pla"])
    except RecursionError:
        print(f"  the old wiring, same critic: RecursionError after {w.drafts} drafts")


def show_memento() -> None:
    print("== Memento: checkpoint, a dead end, roll back, another way")
    conv, cps, log = memento.story()
    for event, detail, turns, tokens, labels in log:
        print(f"  {event:8} {detail:20} turns {turns}  tokens {tokens:3}  checkpoints {labels}")
    print(f"  facts kept: {conv.facts} (plan A's 'customer: unknown' went with the rollback)")
    saved = cps._stack[-1].to_json()
    fresh = memento.Conversation("restarting")
    fresh.restore(memento.Snapshot.from_json(saved))
    print(f"  after a restart, from {len(saved)} bytes of JSON: {len(fresh.turns)} turns, {fresh.tokens} tokens, {fresh.facts}")
    old = memento.BeforeAgent()
    mark = old.checkpoint()
    old.turns.append(("assistant", "plan A: look the customer up by email"))
    old.rollback(mark)
    print(f"  the old checkpoint: rolled back, still {len(old.turns)} turns: {old.turns[-1][1]!r}")


def show_visitor() -> None:
    print("== Visitor: four jobs over one page tree, no methods added to the nodes")
    page = visitor.page()
    chunks = visitor.Chunker().visit(page)
    for path, text in chunks:
        print(f"  chunk  {path:24} {text}")
    print(f"  tokens (match): {visitor.tokens(page)}; plain text (singledispatch): {len(visitor.plain_text(page))} characters")
    print(f"  markdown: {visitor.Markdown().visit(page).count(chr(10)) + 1} lines")
    old = visitor.before_chunks(page)
    print(f"  the old isinstance ladder: {len(old)} chunks; the table's rows are missing: "
          f"{not any('Delivery' in t for _, t in old)}")

    class Quote(visitor.Para):
        pass

    try:
        visitor.Chunker().visit(visitor.Section("New", [visitor.Para("ok"), visitor.Table(["a"], [["b"]]), Quote("hi")]))
    except TypeError as e:
        print(f"  a new node type: TypeError: {e}")


def show_interpreter() -> None:
    print("== Interpreter: a filter language for retrieval metadata")
    q = 'kind = "faq" and (year >= 2025 or tag in ("returns", "refunds")) and not draft = 1'
    tree = interpreter.parse(q)
    print(f"  filter:  {q}")
    print(f"  parsed:  {tree}")
    print(f"  matches: {interpreter.search(interpreter.DOCS, q, tenant='layerbylayer')}")
    print(f"  for the store: {interpreter.to_store(tree)}")
    sneaky = "year >= 2025 or True"
    print(f"  the old eval() with {sneaky!r}: {interpreter.before_search(interpreter.DOCS, sneaky, tenant='layerbylayer')}")
    for bad in (sneaky, 'year >= 2025 or tenant = "brightbricks"', '__import__("os")', 'year >'):
        try:
            print(f"  {bad!r}: {interpreter.search(interpreter.DOCS, bad, tenant='layerbylayer')}")
        except interpreter.FilterError as e:
            print(f"  {bad!r}: FilterError: {e}")


SECTIONS = {"bridge": show_bridge, "flyweight": show_flyweight, "prototype": show_prototype, "iterator": show_iterator,
            "mediator": show_mediator, "memento": show_memento, "visitor": show_visitor, "interpreter": show_interpreter}


def main(names: list[str]) -> None:
    for i, name in enumerate(names or list(SECTIONS)):
        if i:
            print()
        SECTIONS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
