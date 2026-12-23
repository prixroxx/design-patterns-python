"""Tests for part 3: Decorator. Run with `python -m pytest -q`."""
import copy
import pickle

import pytest

from decorator import before
from decorator.classic import Magnetic, Painted, PrintedBlock, Sanded, Toy, price_tag
from decorator.decorators import Caching, ClientDecorator, Retrying, Tracer, Tracing, request_key
from decorator.demo import ANSWERS, QUESTION, make_stack, run, session
from decorator.functional import ask, no_wraps, retry, timed, wrap
from decorator.llm import (
    BadRequest,
    FakeLLM,
    FakeTime,
    LLMClient,
    MidStream,
    RateLimited,
    Request,
    Response,
    TransientError,
)
from decorator.stack import build, find, innermost, layers

Q = Request(QUESTION)


def no_sleep(_seconds):
    pass


# ---------------------------------------------------------------- the classic GoF version

def test_classic_finishes_stack_and_add_up():
    toy = Magnetic(Painted(Sanded(PrintedBlock(12)), colours=3))
    assert isinstance(toy, Toy)
    assert toy.cost() == 24 + 10 + 45 + 16
    assert price_tag(toy) == "printed block (12 g), sanded smooth, painted in 3 colours, with 2 magnets: ₹95"


def test_classic_order_changes_the_description_not_the_cost():
    a = Painted(Sanded(PrintedBlock(10)))
    b = Sanded(Painted(PrintedBlock(10)))
    assert a.cost() == b.cost()
    assert a.describe() != b.describe()


def test_classic_the_same_decorator_twice():
    assert Painted(Painted(PrintedBlock(5), colours=1), colours=1).cost() == 10 + 15 + 15


# ---------------------------------------------------------------- the contract every layer keeps

def every_stack(llm):
    """Each decorator alone, and all three in a few orders. All of them must answer like the bare model."""
    tracer = Tracer()
    yield "bare", llm
    yield "retrying", Retrying(llm, sleep=no_sleep)
    yield "caching", Caching(llm)
    yield "tracing", Tracing(llm, tracer)
    for order in (["tracing", "caching", "retrying"], ["caching", "retrying", "tracing"], ["retrying", "tracing", "caching"]):
        options = {"tracing": {"tracer": tracer}, "retrying": {"sleep": no_sleep}, "caching": {}}
        yield "+".join(order), build(llm, [(n, options[n]) for n in order])


@pytest.mark.parametrize("name", [n for n, _ in every_stack(FakeLLM())])
def test_every_stack_is_an_llm_client_and_gives_the_same_answer(name):
    expected = FakeLLM(ANSWERS).complete(Q)
    client = dict(every_stack(FakeLLM(ANSWERS)))[name]
    assert isinstance(client, LLMClient)
    got = client.complete(Q)
    assert (got.text, got.model, got.input_tokens, got.output_tokens) == (
        expected.text, expected.model, expected.input_tokens, expected.output_tokens)


@pytest.mark.parametrize("name", [n for n, _ in every_stack(FakeLLM())])
def test_every_stack_lets_a_bad_request_through_unchanged(name):
    llm = FakeLLM()
    client = dict(every_stack(llm))[name]
    with pytest.raises(BadRequest):
        client.complete(Request("   "))
    assert len(llm.calls) == 1  # nobody retried it


def test_base_decorator_forwards_complete_and_everything_else():
    llm = FakeLLM()
    d = ClientDecorator(llm)
    assert d.complete(Q) == llm.complete(Q)
    assert d.count_tokens("one two three") == 3
    assert d.answers is llm.answers
    with pytest.raises(AttributeError):
        d.no_such_thing


def test_base_decorator_survives_copy_and_pickle():
    d = ClientDecorator(FakeLLM(ANSWERS))
    assert copy.copy(d).complete(Q).text == ANSWERS[QUESTION]
    assert pickle.loads(pickle.dumps(d)).complete(Q).text == ANSWERS[QUESTION]


# ---------------------------------------------------------------- retrying

def test_retrying_tries_again_on_transient_errors():
    clock = FakeTime()
    llm = FakeLLM(failures=[TransientError(), TransientError()])
    r = Retrying(llm, attempts=3, base_delay=0.5, sleep=clock.sleep, jitter=lambda: 1.0)
    assert r.complete(Q).text.startswith("You asked")
    assert len(llm.calls) == 3
    assert clock.sleeps == [0.5, 1.0]


def test_retrying_gives_up_after_the_last_attempt_and_raises_the_real_error():
    llm = FakeLLM(failures=[TransientError("one"), TransientError("two"), TransientError("three")])
    with pytest.raises(TransientError, match="three"):
        Retrying(llm, attempts=3, sleep=no_sleep).complete(Q)
    assert len(llm.calls) == 3


def test_retrying_does_not_retry_what_it_was_not_told_to():
    llm = FakeLLM(failures=[BadRequest("nope")])
    sleeps = []
    with pytest.raises(BadRequest):
        Retrying(llm, sleep=sleeps.append).complete(Q)
    assert len(llm.calls) == 1 and sleeps == []


def test_retrying_honours_retry_after_but_caps_it():
    r = Retrying(FakeLLM(), max_delay=8.0)
    assert r.delay(1, RateLimited(retry_after=2.5)) == 2.5
    assert r.delay(1, RateLimited(retry_after=600)) == 8.0


def test_retrying_backoff_doubles_caps_and_jitters_between_half_and_all():
    low = Retrying(FakeLLM(), base_delay=1, max_delay=5, jitter=lambda: 0.0)
    high = Retrying(FakeLLM(), base_delay=1, max_delay=5, jitter=lambda: 1.0)
    assert [high.delay(a, TransientError()) for a in (1, 2, 3, 4)] == [1, 2, 4, 5]
    assert [low.delay(a, TransientError()) for a in (1, 2, 3, 4)] == [0.5, 1, 2, 2.5]


def test_retrying_rejects_zero_attempts():
    with pytest.raises(ValueError):
        Retrying(FakeLLM(), attempts=0)


def test_retrying_stream_retries_before_the_first_piece():
    llm = FakeLLM(ANSWERS, failures=[RateLimited()])
    text = "".join(Retrying(llm, sleep=no_sleep).stream(Q))
    assert text == ANSWERS[QUESTION]
    assert len(llm.calls) == 2


def test_retrying_stream_does_not_retry_after_something_was_sent():
    llm = FakeLLM(ANSWERS, failures=[MidStream(TransientError("dropped"), after=3)])
    got = []
    with pytest.raises(TransientError, match="dropped"):
        for piece in Retrying(llm, sleep=no_sleep).stream(Q):
            got.append(piece)
    assert len(got) == 3 and len(llm.calls) == 1  # no second copy of the first three words


# ---------------------------------------------------------------- caching

def test_caching_answers_a_repeat_without_calling_the_model():
    llm = FakeLLM(ANSWERS)
    c = Caching(llm)
    first, second = c.complete(Q), c.complete(Q)
    assert len(llm.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text
    assert (c.hits, c.misses) == (1, 1)


@pytest.mark.parametrize("change", [dict(model="fake-large"), dict(system="Answer in Hindi."), dict(max_tokens=5), dict(prompt="Something else?")])
def test_caching_key_covers_every_field(change):
    llm = FakeLLM(ANSWERS)
    c = Caching(llm)
    c.complete(Q)
    other = c.complete(Request(**{**Q.__dict__, **change}))
    assert other.cached is False and len(llm.calls) == 2


def test_caching_skips_non_deterministic_requests_by_default():
    llm = FakeLLM()
    c = Caching(llm)
    warm = Request("Name a colour", temperature=0.9)
    c.complete(warm), c.complete(warm)
    assert len(llm.calls) == 2 and c.skipped == 2 and c.store == {}


def test_caching_can_be_told_to_cache_everything():
    llm = FakeLLM()
    c = Caching(llm, only_deterministic=False)
    warm = Request("Name a colour", temperature=0.9)
    assert c.complete(warm).cached is False and c.complete(warm).cached is True


def test_caching_does_not_cache_errors():
    llm = FakeLLM(failures=[TransientError()])
    c = Caching(llm)
    with pytest.raises(TransientError):
        c.complete(Q)
    assert c.complete(Q).cached is False and len(llm.calls) == 2


def test_caching_uses_the_store_it_is_given_so_two_clients_can_share_one():
    shared = {}
    llm = FakeLLM(ANSWERS)
    Caching(llm, store=shared).complete(Q)
    assert Caching(llm, store=shared).complete(Q).cached is True
    assert len(llm.calls) == 1


def test_request_key_is_stable_and_unicode_safe():
    a = Request("नमस्ते, कैसे हो?")
    assert request_key(a) == request_key(Request("नमस्ते, कैसे हो?"))
    assert request_key(a) != request_key(Request("नमस्ते, कैसे हो?", model="fake-large"))


# ---------------------------------------------------------------- tracing

def test_tracing_records_a_span_with_time_and_tokens():
    clock = FakeTime()
    tracer = Tracer(clock=clock.now)
    Tracing(FakeLLM(ANSWERS, clock=clock, latency=0.25), tracer).complete(Q)
    (span,) = tracer.spans
    assert span.name == "llm.complete" and span.status == "ok" and span.ms == 250
    assert span.attrs == {"model": "fake-mini", "cached": False, "tokens": 23}


def test_tracing_records_failures_and_lets_them_through():
    tracer = Tracer()
    with pytest.raises(RateLimited):
        Tracing(FakeLLM(failures=[RateLimited()]), tracer).complete(Q)
    assert tracer.spans[0].status == "error: RateLimited"


def test_nested_tracing_layers_make_a_tree():
    tracer = Tracer()
    llm = FakeLLM()
    client = Tracing(Retrying(Tracing(llm, tracer, name="attempt"), sleep=no_sleep), tracer, name="call")
    llm._failures = [TransientError()]
    client.complete(Q)
    assert [(s.name, s.depth, s.status) for s in tracer.spans] == [
        ("call", 0, "ok"), ("attempt", 1, "error: TransientError"), ("attempt", 1, "ok")]


def test_tracing_a_stream_covers_the_whole_read():
    clock = FakeTime()
    tracer = Tracer(clock=clock.now)
    stream = Tracing(FakeLLM(ANSWERS, clock=clock, latency=0.1), tracer).stream(Q)
    assert tracer.spans == []  # nothing happens until someone reads
    text = "".join(stream)
    (span,) = tracer.spans
    assert text == ANSWERS[QUESTION]
    assert span.name == "llm.complete.stream" and span.attrs["pieces"] == len(text.split()) and span.status == "ok"


def test_tracing_a_stream_the_reader_abandons():
    tracer = Tracer()
    stream = Tracing(FakeLLM(ANSWERS), tracer).stream(Q)
    next(stream), next(stream)
    stream.close()
    assert tracer.spans[0].status == "stopped early" and tracer.spans[0].attrs["pieces"] == 2


# ---------------------------------------------------------------- the forwarding trap

def test_a_layer_without_stream_is_skipped_silently():
    """Caching has no stream(), so __getattr__ hands the call straight to the inner client.
    That's a decision, and this test is here so it stays one."""
    llm = FakeLLM(ANSWERS)
    c = Caching(llm)
    "".join(c.stream(Q)), "".join(c.stream(Q))
    assert len(llm.calls) == 2 and c.hits == 0 and c.misses == 0


# ---------------------------------------------------------------- stacking and order

def test_build_reads_outermost_first():
    client = build(FakeLLM(), ["tracing", "caching", "retrying"],
                   registry={"tracing": lambda inner: Tracing(inner, Tracer()), "caching": Caching, "retrying": Retrying})
    assert layers(client) == ["Tracing", "Caching", "Retrying", "FakeLLM"]
    assert isinstance(find(client, Caching), Caching)
    assert find(client, Tracer) is None
    assert isinstance(innermost(client), FakeLLM)


def test_build_rejects_an_unknown_layer():
    with pytest.raises(KeyError, match="unknown layer 'logging'"):
        build(FakeLLM(), ["logging"])


def test_tracing_outside_sees_every_call_the_app_makes():
    client, tracer, clock = make_stack(["tracing", "caching", "retrying"])
    session(client)
    assert [(s.status, s.attrs["cached"]) for s in tracer.spans] == [("ok", False), ("ok", True), ("ok", False)]
    assert [round(s.ms) for s in tracer.spans] == [1800, 0, 400]  # 400 + 1000 wait + 400, then a hit, then a call


def test_tracing_inside_sees_every_call_that_reaches_the_model():
    client, tracer, clock = make_stack(["caching", "retrying", "tracing"])
    session(client)
    assert [s.status for s in tracer.spans] == ["error: RateLimited", "ok", "ok"]
    assert all(round(s.ms) == 400 for s in tracer.spans)  # the wait and the cache hit are invisible here


def test_both_orders_cost_the_same_model_calls():
    for order in (["tracing", "caching", "retrying"], ["caching", "retrying", "tracing"]):
        client, _, _ = make_stack(order)
        session(client)
        assert len(innermost(client).calls) == 3


def test_retrying_outside_caching_still_never_retries_a_hit():
    llm = FakeLLM(ANSWERS, failures=[None, TransientError()])
    client = Retrying(Caching(llm), sleep=no_sleep)
    client.complete(Q)
    assert client.complete(Q).cached is True and len(llm.calls) == 1


def test_the_demo_prints_both_orders():
    out = run(["tracing", "caching", "retrying"])
    assert out.splitlines()[0] == "Tracing -> Caching -> Retrying -> FakeLLM"
    assert "cache hits/misses/skipped: 1/1/1" in out


# ---------------------------------------------------------------- Python's @decorator syntax

def test_function_decorator_keeps_the_name_and_the_original():
    assert ask.__name__ == "ask" and "retrying" in ask.__doc__
    assert hasattr(ask, "__wrapped__")
    bare = no_wraps(lambda: 1)
    assert bare.__name__ == "wrapper"  # what you lose without functools.wraps


def test_function_decorator_retries_and_is_timed():
    llm = FakeLLM(failures=[RateLimited()])
    before_count = len(ask.durations)
    assert ask(llm, "hello").startswith("You asked")
    assert len(llm.calls) == 2 and len(ask.durations) == before_count + 1


def test_wrap_stacks_at_runtime_in_the_same_order_as_the_at_syntax():
    calls = []

    def tag(name):
        def decorate(fn):
            def wrapper(*a):
                calls.append(name)
                return fn(*a)
            return wrapper
        return decorate

    @tag("outer")
    @tag("inner")
    def f():
        return 1

    g = wrap(lambda: 1, tag("outer"), tag("inner"))
    f(), g()
    assert calls == ["outer", "inner", "outer", "inner"]


def test_function_retry_factory_options():
    sleeps = []

    @retry(attempts=2, sleep=sleeps.append, base_delay=0.2)
    def flaky(llm):
        return llm.complete(Q)

    with pytest.raises(TransientError):
        flaky(FakeLLM(failures=[TransientError(), TransientError()]))
    assert sleeps == [0.2]


def test_timed_records_durations_even_when_it_fails():
    @timed
    def boom():
        raise ValueError

    with pytest.raises(ValueError):
        boom()
    assert len(boom.durations) == 1


# ---------------------------------------------------------------- characterisation: before.py

def test_before_cache_ignores_the_model():
    """Bug 1. Ask the small model, then the large one: you get the small one's answer back."""
    client = before.SmartClient(FakeLLM(), cache=True)
    client.complete(Request("Hi", model="fake-mini"))
    large = client.complete(Request("Hi", model="fake-large"))
    assert large.model == "fake-mini" and large.cached is True


def test_before_cache_ignores_the_temperature():
    client = before.SmartClient(FakeLLM(), cache=True)
    client.complete(Request("Name a colour"))
    warm = client.complete(Request("Name a colour", temperature=0.9))
    assert "riffing" not in warm.text


def test_before_retries_a_bad_request_and_sleeps_for_it():
    """Bug 2. An empty prompt fails three times, with 1.5 s of sleeping in between."""
    llm, sleeps = FakeLLM(), []
    with pytest.raises(BadRequest):
        before.SmartClient(llm, retries=2, sleep=sleeps.append).complete(Request(""))
    assert len(llm.calls) == 3 and sleeps == [0.5, 1.0]


def test_after_the_same_stack_gets_both_right():
    llm, sleeps = FakeLLM(), []
    client = Caching(Retrying(llm, sleep=sleeps.append))
    client.complete(Request("Hi", model="fake-mini"))
    assert client.complete(Request("Hi", model="fake-large")).model == "fake-large"
    with pytest.raises(BadRequest):
        client.complete(Request(""))
    assert sleeps == [] and len(llm.calls) == 3
