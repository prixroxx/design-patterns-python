"""Part 14: the other eight patterns. A few tests each: the pattern's promise, its trap, and the old version's bug."""
import copy
import re
import dataclasses
import json
from itertools import islice

import pytest

from remaining import bridge, flyweight, interpreter, iterator, mediator, memento, prototype, visitor
from remaining import demo


# ------------------------------------------------------------------ Bridge

@pytest.mark.parametrize("provider", sorted(bridge.MODELS))
@pytest.mark.parametrize("transport", sorted(bridge.TRANSPORTS))
def test_every_provider_works_over_every_transport(provider, transport):
    m = bridge.make(provider, transport)
    assert m.complete("Is PLA safe?") == f"{provider}@0.0: Is PLA safe?"


def test_the_model_never_asks_which_transport_it_has():
    class Spy:
        name = "spy"

        def __init__(self):
            self.sent = []

        def send(self, route, payload):
            self.sent.append((route, payload))
            return bridge.fake_server(route, payload)

    spy = Spy()
    bridge.NimbusChat(spy, temperature=0.3).complete("hi")
    assert spy.sent == [("/v2/chat", {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.3})]


def test_http_goes_through_json_and_counts_round_trips():
    t = bridge.HttpTransport(latency=0.25)
    m = bridge.AcmeChat(t)
    m.complete("a")
    m.complete("b")
    assert t.calls == 2 and t.seconds == 0.5


def test_cassette_records_once_then_replays_without_the_network():
    http = bridge.HttpTransport()
    tape = {}
    bridge.AcmeChat(bridge.Cassette(http, tape)).complete("hi")
    play = bridge.Cassette(None, tape)
    assert bridge.AcmeChat(play).complete("hi") == "acme@0.0: hi"
    assert http.calls == 1 and play.hits == 1


def test_cassette_key_covers_the_whole_payload():
    tape = {}
    bridge.NimbusChat(bridge.Cassette(bridge.InProcessTransport(), tape)).complete("hi")
    with pytest.raises(LookupError, match="not on the tape"):
        bridge.NimbusChat(bridge.Cassette(None, tape), temperature=0.7).complete("hi")


def test_cassette_key_ignores_dict_order():
    assert bridge.Cassette.key("/r", {"a": 1, "b": 2}) == bridge.Cassette.key("/r", {"b": 2, "a": 1})


def test_a_new_transport_needs_no_change_to_either_model():
    class Counting(bridge.InProcessTransport):
        name = "counting"

    for cls in bridge.MODELS.values():
        assert cls(Counting()).complete("x").endswith(": x")


def test_before_needs_a_class_per_pair_and_one_of_them_replays_stale_answers():
    """The old NimbusCassette keys on the prompt alone, so a changed temperature replays the old reply."""
    tape = {}
    bridge.NimbusCassette(tape).complete("hi")
    assert bridge.NimbusCassette(tape, temperature=0.7).complete("hi") == "nimbus@0.0: hi"
    assert len([c for c in vars(bridge).values() if isinstance(c, type) and c.__name__.startswith(("Acme", "Nimbus"))
                and not issubclass(c, bridge.ChatModel)]) == 4


# ------------------------------------------------------------------ Flyweight

def test_one_token_object_per_distinct_word():
    chunks, vocab = flyweight.index({"a": "your refund arrives", "b": "the refund arrives"})
    assert len(vocab) == 4
    assert chunks[0].tokens[1] is chunks[1].tokens[1] is vocab.get("refund")


def test_tokens_are_frozen_and_vectors_are_tuples():
    tok = flyweight.Vocab().get("refund")
    with pytest.raises(dataclasses.FrozenInstanceError):
        tok.vector = (0.0,)
    assert isinstance(tok.vector, tuple)


def test_tokens_have_no_instance_dict():
    assert not hasattr(flyweight.Vocab().get("refund"), "__dict__")


def test_chunk_keeps_its_own_order_and_source():
    chunks, _ = flyweight.index({"faq#1": "refund the refund"})
    assert chunks[0].source == "faq#1" and chunks[0].text == "refund the refund"
    assert chunks[0].tokens[0] is chunks[0].tokens[2]


def test_chunk_vector_is_the_mean_of_shared_vectors():
    chunks, vocab = flyweight.index({"x": "refund refund"})
    assert chunks[0].vector() == tuple(round(v, 4) for v in vocab.get("refund").vector)


def test_sharing_uses_far_less_memory_on_a_repetitive_corpus():
    texts = flyweight.corpus(400)
    _, shared = flyweight.measure(lambda: flyweight.index(texts))
    _, own = flyweight.measure(lambda: flyweight.naive_index(texts))
    assert own > 20 * shared


def test_shared_mutable_objects_leak_changes_between_documents():
    """The trap: share without freezing, and one document's clean-up changes another's vectors."""
    pool = flyweight.SharedButMutable()
    doc_a = [pool.get("refund")]
    doc_b = [pool.get("refund")]
    before = list(doc_b[0].vector)
    flyweight.normalise_in_place(doc_a)
    assert doc_b[0].vector != before


# ------------------------------------------------------------------ Prototype

def test_clone_gives_each_conversation_its_own_memory_and_settings():
    protos = prototype.Prototypes()
    protos.register("support", prototype.support_agent(prototype.Client("acme")))
    a = protos.spawn("support", name="a")
    a.remember("secret")
    a.settings["approval"]["refund"] = "auto"
    b = protos.spawn("support", name="b")
    assert b.memory == [] and b.settings["approval"]["refund"] == "human" and b.name == "b"


def test_clone_shares_the_client():
    client = prototype.Client("acme")
    a = prototype.support_agent(client).clone()
    assert a.client is client


def test_plain_deepcopy_fails_on_the_client():
    with pytest.raises(TypeError, match="lock"):
        copy.deepcopy(prototype.support_agent(prototype.Client("acme")))


def test_clone_applies_changes_without_touching_the_prototype():
    proto = prototype.support_agent(prototype.Client("acme"))
    c = proto.clone(tools=["lookup_order"])
    assert c.tools == ["lookup_order"] and proto.tools == ["lookup_order", "refund", "send_email"]


def test_registry_knows_what_it_holds():
    protos = prototype.Prototypes()
    protos.register("support", prototype.support_agent(prototype.Client("acme")))
    assert "support" in protos and "sales" not in protos
    with pytest.raises(KeyError):
        protos.spawn("sales")


def test_frozen_cases_copy_safely_with_replace():
    base = prototype.EvalCase("q", "a", ("returns",))
    cases = prototype.variants(base)
    assert len(cases) == 4 and len(set(cases)) == 4
    assert base.temperature == 0.0 and all(c.tags is base.tags for c in cases)


def test_before_shallow_copy_shares_one_customers_memory_with_the_next():
    """The bug: copy.copy makes a new Agent that holds the template's own list."""
    template = prototype.support_agent(prototype.Client("acme"))
    prototype.before_spawn(template, "asha").remember("asha: order 1042")
    assert prototype.before_spawn(template, "kabir").memory == ["asha: order 1042"]


# ------------------------------------------------------------------ Iterator

def test_iterator_fetches_pages_only_as_needed():
    api = iterator.DocsAPI(n=11, page_size=3)
    assert [d["id"] for d in islice(iterator.iter_docs(api), 4)] == ["doc-0", "doc-1", "doc-2", "doc-3"]
    assert api.pages_fetched == 2


@pytest.mark.parametrize("n, size", [(0, 3), (1, 3), (3, 3), (11, 3), (12, 4)])
def test_class_and_generator_iterators_agree(n, size):
    a, b = iterator.DocsAPI(n, size), iterator.DocsAPI(n, size)
    assert list(iterator.PageIterator(a)) == list(iterator.iter_docs(b)) == a.docs
    assert a.pages_fetched == b.pages_fetched


def test_an_iterator_is_one_shot_and_an_iterable_is_not():
    docs = iterator.iter_docs(iterator.DocsAPI())
    assert sum(1 for _ in docs) == 11 and list(docs) == []
    lib = iterator.Library(iterator.DocsAPI())
    assert sum(1 for _ in lib) == sum(1 for _ in lib) == 11


def test_batched_keeps_order_and_the_short_last_batch():
    assert list(iterator.batched(range(7), 3)) == [(0, 1, 2), (3, 4, 5), (6,)]
    assert list(iterator.batched([], 3)) == []


def test_pipeline_is_lazy():
    api = iterator.DocsAPI(n=11, page_size=3)
    first = next(iterator.embed_all(iterator.iter_docs(api), batch_size=4))
    assert first == ("doc-0", 1) and api.pages_fetched == 2  # one batch of four needs two pages


def test_closing_a_stream_early_runs_its_cleanup():
    s = iterator.Stream("one two three four five six")
    assert iterator.first_words(s, 2) == ["one", "two"]
    assert s.log == ["connection opened", "connection closed after 2 tokens"]


def test_break_alone_leaves_a_held_generator_open():
    s = iterator.Stream("one two three")
    tokens = s.tokens()
    for _ in tokens:
        break
    assert s.log == ["connection opened"]
    tokens.close()
    assert s.log[-1] == "connection closed after 1 tokens"


def test_before_fetches_every_page_to_use_four_docs():
    api = iterator.DocsAPI(n=11, page_size=3)
    iterator.all_docs(api)[:4]
    assert api.pages_fetched == 4


# ------------------------------------------------------------------ Mediator

def test_the_team_answers_through_the_room():
    room = mediator.team()
    assert room.run("Is PLA safe for small children?") == "PLA is a plant-based plastic (source: materials#1)."
    assert [d.to for d in room.transcript] == ["planner", "researcher", "writer", "critic", "writer", "critic", "writer", "user"]


def test_members_hold_no_references_to_each_other():
    room = mediator.team()
    for m in room.members.values():
        assert not any(isinstance(v, mediator.Member) for v in vars(m).values())


def test_the_turn_limit_stops_a_loop():
    room = mediator.team(mediator.StubbornCritic())
    assert room.run("Can I return a cracked toy?") == "stopped after 12 turns with no final answer"
    assert len(room.transcript) == 12 and room.answer is None and not room.queue


def test_adding_a_member_changes_only_the_routes():
    room = mediator.team_with_fact_checker()
    assert room.run("Is PLA safe?").endswith("(source: materials#1).")
    assert "fact-checker" in [d.to for d in room.transcript]


def test_every_message_is_in_the_transcript_in_order():
    room = mediator.team()
    room.run("Can I return a cracked toy?")
    assert [d.turn for d in room.transcript] == list(range(1, len(room.transcript) + 1))
    assert room.transcript[0].sender == "user" and room.transcript[-1].to == "user"


def test_before_mutual_references_recurse_until_python_gives_up():
    """The bug: writer and critic call each other, so a critic who is never happy is a RecursionError."""
    w, _ = mediator.before_pair(stubborn=True)
    with pytest.raises(RecursionError):
        w.write(mediator.FACTS["pla"])


def test_before_happy_path_still_works():
    w, _ = mediator.before_pair()
    assert w.write(mediator.FACTS["pla"]) == "PLA is a plant-based plastic (source: materials#1)."


# ------------------------------------------------------------------ Memento

def test_rollback_puts_back_turns_facts_and_tokens():
    conv = memento.Conversation("sys")
    conv.add("user", "hello there")
    cps = memento.Checkpoints()
    cps.save(conv, "start")
    conv.add("assistant", "a long detour that goes nowhere")
    conv.learn("customer", "unknown")
    cps.rollback(conv, "start")
    assert [t.text for t in conv.turns] == ["sys", "hello there"] and conv.facts == {} and conv.tokens == 3


def test_snapshots_cannot_change_after_they_are_taken():
    conv = memento.Conversation("sys")
    snap = conv.save("s")
    conv.add("user", "later")
    assert len(snap.turns) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.tokens = 0


def test_snapshots_share_unchanged_turns():
    conv = memento.Conversation("sys")
    a = conv.save("a")
    conv.add("user", "x")
    b = conv.save("b")
    assert b.turns[0] is a.turns[0]


def test_rollback_drops_later_checkpoints_and_unknown_labels_raise():
    conv, cps = memento.Conversation("sys"), memento.Checkpoints()
    for label in ("a", "b", "c"):
        cps.save(conv, label)
    cps.rollback(conv, "a")
    assert cps.labels == ["a"]
    with pytest.raises(KeyError):
        cps.rollback(conv, "c")


def test_caretaker_keeps_only_the_newest():
    conv, cps = memento.Conversation("sys"), memento.Checkpoints(keep=2)
    for label in ("a", "b", "c"):
        cps.save(conv, label)
    assert cps.labels == ["b", "c"]


def test_snapshot_survives_json():
    conv, cps, _ = memento.story()
    snap = conv.save("now")
    again = memento.Snapshot.from_json(snap.to_json())
    assert again == snap
    fresh = memento.Conversation("other")
    fresh.restore(again)
    assert fresh.turns == conv.turns and fresh.facts == conv.facts and fresh.tokens == conv.tokens


def test_the_story_rolls_back_plan_a():
    conv, cps, log = memento.story()
    assert [e for e, *_ in log].count("rollback") == 1
    assert not any("email" in t.text for t in conv.turns if t.role == "tool")
    assert conv.facts == {"order": "1042"} and cps.labels == ["before lookup", "order found"]


def test_before_checkpoint_is_an_alias_so_rollback_does_nothing():
    old = memento.BeforeAgent()
    mark = old.checkpoint()
    old.turns.append(("assistant", "plan A"))
    old.rollback(mark)
    assert len(old.turns) == 2


# ------------------------------------------------------------------ Visitor

def test_chunker_covers_every_leaf_with_its_heading_path():
    chunks = visitor.Chunker().visit(visitor.page())
    assert len(chunks) == 6
    assert ("Returns > Damaged toys", "Item: Delivery; Refund: only if the toy arrived damaged") in chunks


def test_markdown_renders_headings_by_depth_and_tables():
    md = visitor.Markdown().visit(visitor.page())
    assert md.startswith("# Returns") and "## Damaged toys" in md and "| Toy | full price |" in md
    assert "~~~text\nRETURN-1042-LBL\n~~~" in md


def test_three_dispatch_styles_agree_on_what_is_in_the_page():
    page = visitor.page()
    text = visitor.plain_text(page)
    words = sum(len(t.split()) for _, t in visitor.Chunker().visit(page))
    assert visitor.tokens(page) == len(text.split())
    assert "RETURN-1042-LBL" in text and words > 0


@pytest.mark.parametrize("job", [lambda n: visitor.Chunker().visit(n), lambda n: visitor.Markdown().visit(n),
                                 visitor.plain_text, visitor.tokens])
def test_a_node_type_nobody_handles_is_an_error_not_a_silent_skip(job):
    class Quote:
        text = "hi"

    with pytest.raises(TypeError, match="Quote"):
        job(visitor.Section("s", [Quote()]))


def test_before_ladder_silently_drops_tables():
    """The bug: the isinstance ladder predates tables, so table rows were never indexed."""
    old = visitor.before_chunks(visitor.page())
    assert len(old) == 4 and not any("Delivery" in t for _, t in old)


# ------------------------------------------------------------------ Interpreter

Q = 'kind = "faq" and (year >= 2025 or tag in ("returns", "refunds")) and not draft = 1'


def test_parse_respects_precedence():
    assert interpreter.parse('kind = "a" or kind = "b" and year > 1') == \
        interpreter.Or(interpreter.Cmp("kind", "=", "a"), interpreter.And(interpreter.Cmp("kind", "=", "b"), interpreter.Cmp("year", ">", 1)))


def test_the_filter_finds_the_right_documents():
    assert interpreter.search(interpreter.DOCS, Q, tenant="layerbylayer") == ["lbl-returns", "lbl-refunds"]


def test_printing_a_tree_parses_back_to_the_same_tree():
    tree = interpreter.parse(Q)
    assert interpreter.parse(str(tree)) == tree


@pytest.mark.parametrize("q", ["year >= 2025 or True", 'year >= 2025 or tenant = "brightbricks"', 'not tenant = "layerbylayer"',
                               'tag in ("returns", "pricing")', ""])
def test_no_filter_reaches_another_tenant(q):
    try:
        ids = interpreter.search(interpreter.DOCS, q, tenant="layerbylayer")
    except interpreter.FilterError:
        return
    assert all(i.startswith("lbl-") for i in ids)


@pytest.mark.parametrize("bad, msg", [('__import__("os")', "unknown field"), ("year >", "expected a value"),
                                      ("(year > 1", "expected ')'"), ("year ! 1", "can't read"),
                                      ("year > 1 year", "unexpected"), ("year in 1", "expected '('"), ("   ", "empty")])
def test_bad_filters_get_a_clear_error(bad, msg):
    with pytest.raises(interpreter.FilterError, match=re.escape(msg)):
        interpreter.parse(bad)


def test_filters_have_a_size_limit():
    with pytest.raises(interpreter.FilterError, match="too long"):
        interpreter.parse(" or ".join(["year = 1"] * 60))


def test_missing_fields_and_mixed_types_match_nothing():
    meta = {"year": "2026"}
    assert not interpreter.parse("year >= 2025").matches(meta)
    assert not interpreter.parse('kind != "faq"').matches(meta)


def test_the_same_tree_has_a_second_interpretation():
    assert interpreter.to_store(interpreter.parse('not kind = "faq" or year < 2025')) == \
        {"$or": [{"$nor": [{"kind": {"$eq": "faq"}}]}, {"year": {"$lt": 2025}}]}


def test_before_eval_lets_a_filter_escape_the_tenant():
    """The bug: the tenant clause and the user's text are glued together as Python, and `or` binds loosest."""
    ids = interpreter.before_search(interpreter.DOCS, "year >= 2025 or True", tenant="layerbylayer")
    assert "bb-pricing" in ids


# ------------------------------------------------------------------ the demo

def test_demo_runs_every_section(capsys):
    demo.main([])
    out = capsys.readouterr().out
    assert out.count("== ") == 8 and "Traceback" not in out
