"""Tests for part 11: Facade and Proxy. Run with `python -m pytest -q`."""
import threading
import time

import pytest

from facade_proxy import before
from facade_proxy.classic import TV, Bed, DadRemote, Hotend, PrintButton, Spool, by_hand, evening
from facade_proxy.demo import BURST, DOCS, TENANT, make, run, run_burst
from facade_proxy.facade import DONT_KNOW, Answer, RagService, build
from facade_proxy.parts import (
    Doc,
    HashEmbedder,
    Hit,
    KeywordReranker,
    MemoryStore,
    PromptBuilder,
    chunk,
    cited,
    words,
)
from facade_proxy.provider import FakeClock, HostedModel, Overloaded, Provider, scripted_answer
from facade_proxy.proxy import ModelProxy, RateLimited, TokenBucket
from facade_proxy.pythonic import Lazy, Settings


class EchoModel:
    """The simplest Model: records prompts and answers from the first source, like the provider does."""

    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return scripted_answer(prompt)


def service(model=None, clock=None):
    return build(model or EchoModel(), clock=clock, docs=DOCS)


# ---------------------------------------------------------------- the classic versions

def test_the_print_button_runs_every_subsystem_in_the_right_order():
    steps = PrintButton().press("shadow-puzzle.3mf")
    assert steps == ["sliced shadow-puzzle-0.2mm.gcode", "bed at 60 C", "nozzle at 220 C", "bed levelled",
                     "PLA loaded", "printing shadow-puzzle-0.2mm.gcode"]


def test_the_button_knows_the_temperatures_for_each_material():
    steps = PrintButton().press("whistle.3mf", "PETG")
    assert "bed at 75 C" in steps and "nozzle at 250 C" in steps


def test_the_same_steps_by_hand_in_a_plausible_order_fail():
    with pytest.raises(RuntimeError, match="cold bed"):
        by_hand("shadow-puzzle.3mf")


def test_the_subsystems_still_work_on_their_own():
    """A facade doesn't hide the parts. Someone who knows what they're doing can still use them directly."""
    button = PrintButton()
    assert button.bed.heat(65) == "bed at 65 C" and button.bed.level() == "bed levelled"
    with pytest.raises(RuntimeError, match="cold nozzle"):
        Spool().load(Hotend(), "PLA")


def test_the_button_uses_the_parts_it_is_given():
    bed = Bed()
    PrintButton(bed=bed).press("x.3mf")
    assert bed.temp == 60


def test_dad_remote_does_not_switch_the_tv_on_until_a_video_is_asked_for():
    start = TV.switched_on
    remote = DadRemote()
    assert TV.switched_on == start
    remote.play("The End of the Universe")
    remote.play("Elements")
    assert TV.switched_on == start + 1  # once, not per video


def test_dad_remote_stops_after_the_limit():
    out = evening(DadRemote(limit=3), ["a", "b", "c", "d", "e"])
    assert out[:3] == ["playing a", "playing b", "playing c"]
    assert out[3:] == ["that's enough screens for today, let's build something"] * 2


def test_a_remote_with_no_videos_left_never_switches_the_tv_on():
    start = TV.switched_on
    evening(DadRemote(limit=0), ["a"])
    assert TV.switched_on == start


def test_client_code_works_the_same_with_the_tv_or_the_proxy():
    assert evening(TV(), ["a", "b"]) == evening(DadRemote(), ["a", "b"])


# ---------------------------------------------------------------- the parts

def test_words_drops_common_words_and_plurals():
    assert words("When will my refunds arrive?") == ["refund", "arrive"]
    assert words("glass") == ["glass"]  # a double s isn't a plural


def test_chunk_packs_sentences_and_numbers_them():
    doc = Doc("d", "t", "T", "One two three. Four five six. Seven eight nine.")
    chunks = chunk(doc, max_words=6)
    assert [c.text for c in chunks] == ["One two three. Four five six.", "Seven eight nine."]
    assert [c.ref for c in chunks] == ["d#1", "d#2"]
    assert {c.tenant for c in chunks} == {"t"}


def test_hash_embedder_is_unit_length_and_deterministic():
    e = HashEmbedder()
    v = e.embed("return a cracked toy")
    assert abs(sum(x * x for x in v) - 1.0) < 1e-9
    assert v == HashEmbedder().embed("return a cracked toy")
    assert e.calls == 1


def test_store_filters_before_it_scores():
    e, store = HashEmbedder(), MemoryStore()
    chunks = [c for d in DOCS for c in chunk(d)]
    store.add(chunks, [e.embed(c.text) for c in chunks])
    q = e.embed("restocking fee")
    assert {h.chunk.tenant for h in store.search(q)} == {"brightbricks"}
    assert store.search(q, where={"tenant": "layerbylayer"}) == []


def test_reranker_prefers_chunks_with_more_of_the_question_words():
    def hit(ref, text, score):
        return Hit(chunk(Doc(ref, "t", "T", text))[0], score)

    hits = [hit("a", "printing filament colours", 0.9), hit("b", "return a cracked toy", 0.5)]
    assert [h.chunk.doc_id for h in KeywordReranker(keep=1).rerank("can I return a cracked toy", hits)] == ["b"]


def test_prompt_builder_numbers_sources_from_one():
    hits = [Hit(c, 1.0) for c in chunk(DOCS[0])]
    prompt = PromptBuilder().build("q?", hits)
    assert "[1] You can return any toy" in prompt and "[2] " in prompt and "Question: q?" in prompt


def test_cited_maps_numbers_to_refs_and_ignores_made_up_ones():
    hits = [Hit(c, 1.0) for c in chunk(DOCS[0])]
    assert cited("See [2] and [1], also [2] and [9].", hits) == ("returns#2", "returns#1")


# ---------------------------------------------------------------- the provider (the thing being protected)

def test_opening_a_session_costs_setup_time():
    clock = FakeClock()
    provider = Provider(clock)
    HostedModel(provider)
    assert provider.sessions == 1 and clock.now() == 2.0


def test_provider_refuses_the_sixth_request_in_a_second():
    clock = FakeClock()
    provider = Provider(clock, call_seconds=0.0)
    for _ in range(5):
        provider.serve("[1] x")
    with pytest.raises(Overloaded) as e:
        provider.serve("[1] x")
    assert e.value.retry_after == pytest.approx(1.0)
    clock.sleep(1.0)
    provider.serve("[1] x")  # the window has moved on
    assert provider.refused == 1 and provider.busiest_second() == 5


def test_scripted_answer_cites_the_first_source_or_says_it_does_not_know():
    assert scripted_answer("Sources:\n[1] Orders leave in two days. More.\nQuestion") == "Orders leave in two days [1]."
    assert scripted_answer("Sources:\n(none)") == "I don't know."


# ---------------------------------------------------------------- the facade

def test_one_call_answers_from_the_tenant_documents_with_sources():
    a = service().ask("When do I get my refund?", tenant=TENANT)
    assert isinstance(a, Answer) and a.model_called
    assert a.text == "Refunds go back to the card you paid with within five working days [1]."
    assert a.sources == ("returns#3",) and a.tenant == TENANT


@pytest.mark.parametrize("question", BURST + ["Is there a restocking fee on returns?", "Do you sell telescopes?"])
def test_the_facade_never_returns_another_tenants_documents(question):
    s = service()
    hits = s.retrieve(question, tenant=TENANT)
    assert all(h.chunk.tenant == TENANT for h in hits)
    assert s.store.searches == [{"tenant": TENANT}]


def test_tenant_is_required_and_keyword_only():
    s = service()
    with pytest.raises(TypeError):
        s.ask("When do I get my refund?", TENANT)  # positional: easy to swap with the question by mistake
    with pytest.raises(ValueError, match="tenant is required"):
        s.ask("When do I get my refund?", tenant="")


def test_nothing_relevant_means_no_model_call():
    model = EchoModel()
    a = service(model).ask("Do you sell telescopes?", tenant=TENANT)
    assert a.text == DONT_KNOW and a.sources == () and not a.model_called
    assert model.prompts == []


def test_every_prompt_is_built_the_one_way():
    model = EchoModel()
    s = service(model)
    for q in BURST:
        s.ask(q, tenant=TENANT)
    assert all(p.startswith("Answer the customer's question using only the sources below.") for p in model.prompts)


def test_retrieve_is_one_level_down_and_calls_no_model():
    model = EchoModel()
    hits = service(model).retrieve("Can I return a cracked toy?", tenant=TENANT)
    assert [h.chunk.ref for h in hits][0] == "returns#1" and model.prompts == []


def test_the_parts_are_still_reachable_for_whoever_needs_them():
    s = service()
    assert isinstance(s.store, MemoryStore) and isinstance(s.embedder, HashEmbedder)
    assert len(s.store.rows) == 7


def test_add_returns_the_number_of_chunks():
    s = build(EchoModel())
    assert s.add(DOCS[:2]) == 5


def test_settings_that_callers_may_change_are_keywords_to_build():
    s = build(EchoModel(), docs=DOCS, keep=1, k=2, min_score=0.3)
    assert (s.reranker.keep, s.k, s.min_score) == (1, 2, 0.3)


@pytest.mark.parametrize("kind", ["echo", "hosted", "proxy"])
def test_the_facade_works_with_any_model(kind):
    """The facade takes a Model. The real one, a fake one and the proxy all fit, which is what lets
    the proxy be slipped in without the facade knowing."""
    clock = FakeClock()
    provider = Provider(clock)
    model = {"echo": EchoModel, "hosted": lambda: HostedModel(provider),
             "proxy": lambda: ModelProxy(lambda: HostedModel(provider), clock=clock)}[kind]()
    a = build(model, clock=clock, docs=DOCS).ask("Can I return a cracked toy?", tenant=TENANT)
    assert a.text == "You can return any toy within 30 days of delivery [1]." and a.sources == ("returns#1",)


def test_answer_records_how_long_it_took_on_the_clock():
    clock = FakeClock()
    s, proxy, provider = make(clock)
    first = s.ask("When do I get my refund?", tenant=TENANT)
    second = s.ask("When do I get my refund?", tenant=TENANT)
    assert first.seconds == pytest.approx(2.05) and second.seconds == pytest.approx(0.05)


# ---------------------------------------------------------------- the proxy: lazy loading

def test_nothing_is_loaded_until_the_first_question():
    s, proxy, provider = make()
    assert not proxy.loaded and provider.sessions == 0 and s.clock.now() == 0.0
    s.ask("Do you sell telescopes?", tenant=TENANT)  # no model needed for this one
    assert not proxy.loaded
    s.ask("When do I get my refund?", tenant=TENANT)
    assert proxy.loaded and provider.sessions == 1 and proxy.loads == 1


def test_the_real_model_is_made_once():
    s, proxy, provider = make()
    for q in BURST:
        s.ask(q, tenant=TENANT)
    assert provider.sessions == 1 and proxy.loads == 1


def test_close_drops_the_real_model_and_the_next_call_makes_a_new_one():
    s, proxy, provider = make()
    s.ask("When do I get my refund?", tenant=TENANT)
    proxy.close()
    assert not proxy.loaded
    s.ask("When do I get my refund?", tenant=TENANT)
    assert provider.sessions == 2


def test_concurrent_first_calls_make_one_model():
    made = []

    class Slow:
        def __init__(self):
            time.sleep(0.02)  # real time, so the threads really overlap inside the factory
            made.append(self)

        def complete(self, prompt):
            return "ok"

    proxy = ModelProxy(Slow, clock=FakeClock())
    n = 16
    gate = threading.Barrier(n)
    results = []

    def call():
        gate.wait()
        results.append(proxy.complete("hi"))

    threads = [threading.Thread(target=call) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1 and results == ["ok"] * n and proxy.loads == 1


def test_the_proxy_answers_exactly_what_the_real_model_answers():
    clock = FakeClock()
    real = HostedModel(Provider(clock))
    proxy = ModelProxy(lambda: HostedModel(Provider(clock)), clock=clock)
    prompt = "Sources:\n[1] Orders leave in two days.\nQuestion: x"
    assert proxy.complete(prompt) == real.complete(prompt)


# ---------------------------------------------------------------- the proxy: rate limiting

def test_token_bucket_starts_full_then_makes_you_wait():
    clock = FakeClock()
    b = TokenBucket(rate=2, burst=3, clock=clock)
    assert [b.try_take() for _ in range(3)] == [0.0, 0.0, 0.0]
    assert b.try_take() == pytest.approx(0.5)
    clock.sleep(0.5)
    assert b.try_take() == 0.0


def test_token_bucket_never_fills_past_its_burst():
    clock = FakeClock()
    b = TokenBucket(rate=2, burst=3, clock=clock)
    clock.sleep(60)
    assert [b.try_take() for _ in range(4)][-1] > 0
    assert b.worst_second() == 5


@pytest.mark.parametrize("rate, burst", [(0, 3), (-1, 3), (2, 0)])
def test_token_bucket_rejects_nonsense(rate, burst):
    with pytest.raises(ValueError):
        TokenBucket(rate=rate, burst=burst, clock=FakeClock())


@pytest.mark.parametrize("rate, burst", [(1, 4), (2, 3), (3, 2), (4, 1)])
def test_a_bucket_sized_by_burst_plus_rate_never_trips_the_provider(rate, burst):
    s, proxy, provider = make(rate=rate, burst=burst)
    s.ask("When do I get my refund?", tenant=TENANT)
    for _ in range(4):
        run_burst(s, provider)
    assert provider.refused == 0 and provider.busiest_second() <= provider.max_per_second


def test_a_bucket_sized_by_the_rate_alone_trips_the_provider():
    """"Five a second" sounds like rate=5. With a burst of 5 on top, the first second can see ten."""
    s, proxy, provider = make(rate=5, burst=5)
    with pytest.raises(Overloaded):
        for _ in range(3):
            run_burst(s, provider)


def test_waiting_callers_are_spread_out_not_refused():
    s, proxy, provider = make()
    s.ask("When do I get my refund?", tenant=TENANT)
    s.clock.sleep(5)
    rows = run_burst(s, provider)
    assert [round(r["waited"], 2) for r in rows][:3] == [0.0, 0.0, 0.0]
    assert all(r["waited"] > 0 for r in rows[3:])
    assert proxy.waited == pytest.approx(sum(r["waited"] for r in rows))


def test_raise_mode_refuses_before_the_provider_is_asked():
    s, proxy, provider = make(on_limit="raise")
    with pytest.raises(RateLimited) as e:
        for q in BURST:
            s.ask(q, tenant=TENANT)
    assert e.value.retry_after > 0
    assert proxy.calls == 3 and len(provider.served) == 3 and provider.refused == 0 and proxy.rejected == 1


def test_wait_mode_gives_up_past_max_wait():
    clock = FakeClock()
    proxy = ModelProxy(EchoModel, clock=clock, limiter=TokenBucket(rate=0.1, burst=1, clock=clock), max_wait=2.0)
    proxy.complete("[1] a")
    with pytest.raises(RateLimited):
        proxy.complete("[1] b")  # the next token is ten seconds away
    assert clock.now() == 0.0  # it didn't sleep first and then give up


def test_on_limit_must_be_wait_or_raise():
    with pytest.raises(ValueError):
        ModelProxy(EchoModel, clock=FakeClock(), on_limit="maybe")


def test_one_shared_proxy_keeps_two_entry_points_under_the_limit_together():
    """The fix for bug 3: one proxy per real model, shared by everything that uses it."""
    clock = FakeClock()
    provider = Provider(clock)
    proxy = ModelProxy(lambda: HostedModel(provider), clock=clock, limiter=TokenBucket(rate=2, burst=3, clock=clock))
    web, slack = build(proxy, clock=clock, docs=DOCS), build(proxy, clock=clock, docs=DOCS)
    for q in BURST:
        web.ask(q, tenant=TENANT)
        slack.ask(q, tenant=TENANT)
    assert provider.refused == 0 and provider.busiest_second() <= 5 and provider.sessions == 1


# ---------------------------------------------------------------- the Python way

def test_lazy_forwards_attributes_and_makes_the_object_on_first_use():
    made = []
    lazy = Lazy(lambda: made.append(1) or [1, 2])
    assert made == []
    lazy.append(3)
    assert made == [1] and lazy.count(3) == 1


def test_lazy_does_not_forward_special_methods():
    """The trap: len(), iteration and operators look on the type, so __getattr__ never sees them."""
    lazy = Lazy(lambda: [1, 2])
    with pytest.raises(TypeError):
        len(lazy)
    with pytest.raises(TypeError):
        iter(lazy)


def test_lazy_forwards_attribute_assignment_too():
    class Box:
        pass

    lazy = Lazy(Box)
    lazy.colour = "teal"
    assert lazy._get().colour == "teal"


def test_cached_property_reads_once():
    s = Settings(lambda: {"rate": 2})
    assert s.reads == 0
    assert s.values == {"rate": 2} and s.values == {"rate": 2}
    assert s.reads == 1


# ---------------------------------------------------------------- the demo

def test_demo_runs_end_to_end():
    out = run()
    assert "model loaded: False, provider sessions: 0" in out
    assert "busiest second had 4 requests (limit 5), refused 0" in out
    assert "same burst, proxy set to raise: 3 sent" in out
    assert "burst: request 5 of 8 failed" in out


# ---------------------------------------------------------------- characterisation tests for before.py

def test_before_slack_bot_answers_from_another_tenants_documents():
    """Bug 1. The Slack copy was made before the tenant filter was added to the web version."""
    app = before.SupportApp(Provider(FakeClock()), DOCS)
    reply = app.ask_slack("Is there a restocking fee on returns?", TENANT)
    assert "Bright Bricks" in reply and "bb-returns#1" in reply


def test_before_pays_for_the_model_at_startup_even_if_nobody_asks():
    """Bug 2. The client is made in __init__: every start, health check and ingest-only run pays it."""
    clock = FakeClock()
    provider = Provider(clock)
    before.SupportApp(provider, DOCS)
    assert provider.sessions == 1 and clock.now() == 2.0


def test_before_limiter_is_new_every_call_so_it_never_limits():
    """Bug 3. Each call builds a full bucket, takes one token and throws the bucket away."""
    provider = Provider(FakeClock())
    app = before.SupportApp(provider, DOCS)
    with pytest.raises(Overloaded):
        for q in BURST:
            app.ask_web(q, TENANT)
    assert provider.refused == 1


def test_the_refactor_fixes_all_three():
    s, proxy, provider = make()
    assert provider.sessions == 0  # bug 2
    assert all(h.chunk.tenant == TENANT for h in s.retrieve("Is there a restocking fee on returns?", tenant=TENANT))  # bug 1
    for _ in range(3):
        run_burst(s, provider)
    assert provider.refused == 0  # bug 3
