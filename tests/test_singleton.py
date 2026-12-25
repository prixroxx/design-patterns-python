"""Tests for part 13: Singleton. Run with `python -m pytest -q`.

Singletons are global state, so this file is careful to leave none behind: the autouse fixture
resets every singleton in classic.py and before.py, and the cached factories, before and after
each test. That fixture is itself the strongest argument in the post.
"""
import asyncio
import contextvars
import copy
import logging
import multiprocessing
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from singleton import before, classic, factories, fine
from singleton.classic import (
    Borg,
    FilamentShelf,
    NaivePrintQueue,
    Printer,
    PrintQueue,
    SingletonMeta,
    Spoolroom,
    singleton,
)
from singleton.container import App, Assistant, TenantClients, build_app
from singleton.demo import (
    check_with_fake,
    check_with_real,
    per_process_report,
    race_once,
    run,
    run_order,
    run_order_injected,
)
from singleton.lifespan import AsyncModelClient, State, lifespan, run_server, serve
from singleton.provider import KEYS, ConnectionPool, Embedder, FakeEmbedder, ModelClient, Provider
from singleton.scope import (
    CurrentRequest,
    Request,
    current,
    handle_with_contextvar,
    handle_with_global,
    request_scope,
    three_at_once,
)
from singleton.settings import Settings

LBL, BB = "layerbylayer", "brightbricks"
HAS_FORK = "fork" in multiprocessing.get_all_start_methods()


def _reset():
    classic.reset_all()
    before.reset_for_tests()
    factories.get_settings.cache_clear()
    factories.cached_embedder.cache_clear()
    factories.shared_embedder.reset()
    CurrentRequest.tenant = None


@pytest.fixture(autouse=True)
def clean():
    saved = before.PROVIDER
    _reset()
    yield
    before.PROVIDER = saved
    _reset()


def in_fork(fn):
    """Run fn in a forked child and return what it returns."""
    with multiprocessing.get_context("fork").Pool(1) as pool:
        return pool.apply(fn)


def stampede(fn, n=8):
    """n threads call fn at the same moment. Returns what each got back."""
    gate = threading.Barrier(n)
    got = []
    lock = threading.Lock()

    def call():
        gate.wait()
        r = fn()
        with lock:
            got.append(r)

    threads = [threading.Thread(target=call) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return got


# ================================================================ classic.py

def test_print_queue_is_one_queue():
    me, son = PrintQueue(), PrintQueue()
    me.add("hinge")
    son.add("shadow puzzle")
    assert me is son and me.jobs == ["hinge", "shadow puzzle"]


def test_print_queue_hands_out_jobs_in_order():
    q = PrintQueue()
    q.add("hinge")
    q.add("puzzle")
    assert PrintQueue().next() == "hinge" and PrintQueue().next() == "puzzle" and PrintQueue().next() is None


def test_naive_queue_is_emptied_by_init_on_every_call():
    a = NaivePrintQueue()
    a.add("hinge")
    b = NaivePrintQueue()
    assert a is b and a.jobs == []


def test_print_queue_under_threads_is_still_one():
    got = stampede(PrintQueue, 16)
    assert len({id(g) for g in got}) == 1


def test_print_queue_reset_gives_a_new_queue():
    a = PrintQueue()
    PrintQueue._reset_for_tests()
    assert PrintQueue() is not a


def test_metaclass_ignores_later_arguments():
    p = Printer()
    q = Printer(nozzle=0.6)
    assert p is q and q.nozzle == 0.4


def test_metaclass_keeps_one_instance_per_class():
    class Plotter(metaclass=SingletonMeta):
        pass

    class FastPrinter(Printer):
        pass

    assert Plotter() is Plotter() and FastPrinter() is FastPrinter()
    assert FastPrinter() is not Printer() and isinstance(FastPrinter(), Printer)


def test_metaclass_singleton_can_ask_for_another_in_its_init():
    """With a plain Lock this would deadlock: the outer call holds it while __init__ asks again."""
    class Workshop(metaclass=SingletonMeta):
        def __init__(self):
            self.printer = Printer()

    assert Workshop().printer is Printer()


def test_metaclass_singleton_is_still_a_class():
    assert isinstance(Printer(), Printer)


def test_decorator_singleton_is_one_shelf():
    assert FilamentShelf() is FilamentShelf()


def test_decorator_singleton_breaks_isinstance_and_subclassing():
    with pytest.raises(TypeError):
        isinstance(FilamentShelf(), FilamentShelf)
    with pytest.raises(TypeError):
        class Bigger(FilamentShelf):  # noqa: F841  a function can't be a base class
            pass
    assert isinstance(FilamentShelf(), FilamentShelf.__wrapped__)


def test_decorator_keeps_one_instance_per_decorated_class():
    @singleton
    class A:
        pass

    @singleton
    class B:
        pass

    assert A() is A() and A() is not B()


def test_borg_shares_state_not_identity():
    x, y = Spoolroom(), Spoolroom()
    x.put("dinosaur")
    assert x is not y and y.waiting == ["dinosaur"] and x.__dict__ is y.__dict__


def test_borg_shares_state_across_every_subclass():
    """One _shared dict on the base class: every Borg subclass sees every other's attributes."""
    class Kitchen(Borg):
        pass

    Spoolroom().put("rocket")
    assert Kitchen().waiting == ["rocket"]


def test_copying_or_pickling_a_new_singleton_gives_back_the_same_one():
    """copy and pickle make objects by calling cls.__new__, which here returns the one instance."""
    q = PrintQueue()
    assert copy.copy(q) is q and pickle.loads(pickle.dumps(q)) is q


def test_copying_or_pickling_a_metaclass_singleton_makes_a_second_one():
    """They call __new__ directly, which never goes through the metaclass's __call__."""
    p = Printer()
    assert copy.copy(p) is not p and pickle.loads(pickle.dumps(p)) is not p


def test_pickling_a_decorated_singleton_fails():
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(FilamentShelf())


def test_copying_a_borg_breaks_the_sharing():
    """The copy gets its own __dict__ (a shallow copy of the shared one), so it quietly stops being a Borg."""
    x = Spoolroom()
    y = copy.copy(x)
    y.label = "copied"
    assert x.__dict__ is not y.__dict__ and not hasattr(Spoolroom(), "label")


def test_a_second_instance_is_always_one_call_away():
    """No private constructors: object.__new__ ignores whatever __new__ says."""
    assert object.__new__(PrintQueue) is not PrintQueue()


def test_classic_main_tells_the_story():
    out = classic.main()
    assert "one queue? True" in out and "jobs: []" in out and "nozzle 0.4" in out
    assert "TypeError" in out and "x is y: False" in out


# ================================================================ before.py: the five bugs

def test_before_answers_both_tenants():
    before.PROVIDER = Provider()
    assert before.answer("Where is my order?", LBL) == "answer to '[small-v1] Where is my order?'"


def test_before_bills_the_second_tenant_to_the_first_tenants_key():
    """Bug 1. LLMClient(key) returns the first client, and the key of every later call is ignored."""
    before.PROVIDER = p = Provider()
    before.answer("Where is my order?", LBL)
    before.answer("Where is my order?", BB)
    assert p.billed == {KEYS[LBL]: 2} and KEYS[BB] not in p.billed


def test_before_whichever_tenant_comes_first_pays_for_everyone():
    before.PROVIDER = p = Provider()
    before.answer("q", BB)
    before.answer("q", LBL)
    assert p.billed == {KEYS[BB]: 2}


def test_before_lazy_singleton_makes_several_clients_under_threads():
    """Bug 2. Check, then slow construction, then assign: every thread that checks during the warm-up builds one."""
    made, distinct = before.race(n=8, warmup=0.05)
    assert made >= 2 and distinct >= 2


def test_before_race_leaves_the_real_provider_alone():
    saved = before.PROVIDER
    before.race(n=2, warmup=0.0)
    assert before.PROVIDER is saved and before.LLMClient._instance is None


def test_before_settings_ignore_an_environment_changed_after_first_use(monkeypatch):
    """Bug 3, part one. Read once, at first use: a test that sets the environment after any other test touched Settings sees nothing."""
    monkeypatch.setenv("ASSISTANT_MODEL", "small-v1")
    assert before.Settings().model == "small-v1"
    monkeypatch.setenv("ASSISTANT_MODEL", "large-v2")
    assert before.Settings().model == "small-v1"


def test_before_settings_read_whatever_the_first_caller_had(monkeypatch):
    monkeypatch.setenv("ASSISTANT_MAX_TOKENS", "64")
    before.Settings()
    monkeypatch.delenv("ASSISTANT_MAX_TOKENS")
    assert before.Settings().max_tokens == 64


def test_before_model_cache_makes_test_results_depend_on_order():
    """Bug 3, part two. A fake put in the shared cache by one test answers the next."""
    assert run_order([check_with_fake, check_with_real]) == ["fake", "fake"]
    assert run_order([check_with_real, check_with_fake]) == ["real", "fake"]


def test_before_model_cache_is_shared_by_every_instance():
    before.ModelCache().put("embedder", FakeEmbedder())
    assert before.ModelCache().get("embedder").name == "fake"


def test_before_reset_hook_is_what_keeps_this_file_honest():
    before.ModelCache().put("embedder", FakeEmbedder())
    before.reset_for_tests()
    assert before.ModelCache._models == {}


def test_before_answer_can_only_be_faked_by_patching_a_module_global(monkeypatch):
    """The hidden dependency: answer()'s signature has no provider, so a test has to know where to patch."""
    fake = Provider()
    monkeypatch.setattr(before, "PROVIDER", fake)
    before.answer("q", LBL)
    assert fake.billed[KEYS[LBL]] == 1


@pytest.mark.skipif(not HAS_FORK, reason="needs fork")
def test_before_forked_child_gets_the_parents_pool():
    """Bug 4. The child inherits the module global, so it uses connections opened by its parent."""
    parent = before.get_pool()
    opened_by, child, conns = in_fork(before.pool_report)
    assert opened_by == os.getpid() and child != os.getpid() and conns == parent.conns


def test_before_pool_knows_it_isnt_owned_by_the_child():
    pool = ConnectionPool()
    pool.pid = -1  # what a forked child sees: a pool opened by another process
    assert not pool.owned_here()


def test_before_async_client_breaks_on_the_second_event_loop():
    """Bug 5. The first asyncio.run() binds the singleton to its loop; the loop closes, the singleton doesn't."""
    assert asyncio.run(before.answer_stream("hello")) == "answer to 'hello'"
    with pytest.raises(RuntimeError, match="Event loop is closed"):
        asyncio.run(before.answer_stream("hello again"))


def test_before_async_client_works_again_only_after_a_reset():
    asyncio.run(before.answer_stream("one"))
    before.reset_for_tests()
    assert asyncio.run(before.answer_stream("two")) == "answer to 'two'"


def test_before_async_client_is_one_instance():
    assert before.AsyncLLMClient() is before.AsyncLLMClient()


# ================================================================ settings.py

def test_settings_from_a_mapping():
    s = Settings.from_env({"ASSISTANT_MODEL": "large-v2", "ASSISTANT_MAX_TOKENS": "512"})
    assert s == Settings(model="large-v2", max_tokens=512)


def test_settings_defaults_when_nothing_is_set():
    assert Settings.from_env({}) == Settings()


def test_settings_are_frozen():
    with pytest.raises(AttributeError):
        Settings().model = "other"  # type: ignore[misc]


def test_settings_validate_on_construction():
    with pytest.raises(ValueError, match="max_tokens"):
        Settings.from_env({"ASSISTANT_MAX_TOKENS": "0"})


def test_two_tests_with_different_settings_dont_meet():
    a = Settings.from_env({"ASSISTANT_MODEL": "small-v1"})
    b = Settings.from_env({"ASSISTANT_MODEL": "large-v2"})
    assert (a.model, b.model) == ("small-v1", "large-v2")


# ================================================================ factories.py: the module and functools.cache

def test_a_module_is_imported_once():
    import importlib
    import sys
    assert importlib.import_module("singleton.factories") is factories is sys.modules["singleton.factories"]


def test_cached_factory_returns_one_value():
    assert factories.get_settings() is factories.get_settings()


def test_cached_factory_reads_the_environment_once(monkeypatch):
    monkeypatch.setenv("ASSISTANT_MODEL", "large-v2")
    assert factories.get_settings().model == "large-v2"
    monkeypatch.setenv("ASSISTANT_MODEL", "small-v1")
    assert factories.get_settings().model == "large-v2"
    factories.get_settings.cache_clear()
    assert factories.get_settings().model == "small-v1"


def test_functools_cache_can_call_the_factory_more_than_once_under_threads():
    """lru_cache is thread-safe for its dict, not for your function: concurrent misses all call it."""
    calls = []

    def slow():
        time.sleep(0.05)
        calls.append(1)
        return object()

    import functools
    cached = functools.cache(slow)
    got = stampede(cached, 8)
    assert len(calls) >= 2 and len({id(g) for g in got}) >= 2


def test_once_runs_the_factory_exactly_once_under_threads():
    calls = []

    @factories.once
    def slow():
        time.sleep(0.05)
        calls.append(1)
        return object()

    got = stampede(slow, 16)
    assert len(calls) == 1 and len({id(g) for g in got}) == 1 and slow.made


def test_once_reset_makes_a_new_value():
    @factories.once
    def make():
        return object()

    a = make()
    make.reset()
    assert not make.made and make() is not a


def test_once_keeps_the_factorys_name_and_doc():
    assert factories.shared_embedder.__name__ == "shared_embedder"


def test_once_does_not_cache_a_failure():
    tries = []

    @factories.once
    def flaky():
        tries.append(1)
        if len(tries) == 1:
            raise ConnectionError("provider down")
        return "client"

    with pytest.raises(ConnectionError):
        flaky()
    assert flaky() == "client" and len(tries) == 2


def test_race_once_opens_one_client():
    assert race_once(8, 0.05) == (1, 1)


# ================================================================ container.py: a composition root

def test_build_app_wires_an_assistant():
    app = build_app(Settings(), Provider(), embedder=FakeEmbedder())
    assert isinstance(app, App) and isinstance(app.assistant, Assistant)
    assert app.assistant.answer("q", tenant=LBL) == "answer to '[small-v1] q'"


def test_each_tenant_is_billed_to_its_own_key():
    app = build_app(provider=Provider(), embedder=FakeEmbedder())
    app.assistant.answer("q", tenant=LBL)
    app.assistant.answer("q", tenant=BB)
    app.assistant.answer("q", tenant=LBL)
    assert app.provider.billed == {KEYS[LBL]: 2, KEYS[BB]: 1} and len(app.clients) == 2


def test_tenant_clients_reuse_a_tenants_client():
    clients = TenantClients(Provider())
    assert clients.for_tenant(LBL) is clients.for_tenant(LBL) is not clients.for_tenant(BB)


def test_tenant_clients_make_one_per_tenant_under_threads():
    p = Provider(warmup=0.05)
    clients = TenantClients(p)
    got = stampede(lambda: clients.for_tenant(LBL), 12)
    assert p.clients == 1 and len({id(g) for g in got}) == 1


def test_tenant_clients_close_every_client():
    clients = TenantClients(Provider())
    a, b = clients.for_tenant(LBL), clients.for_tenant(BB)
    clients.close()
    assert a.pool.closed and b.pool.closed and len(clients) == 0


def test_unknown_tenant_is_an_error_not_someone_elses_key():
    app = build_app(provider=Provider(), embedder=FakeEmbedder())
    with pytest.raises(KeyError):
        app.assistant.answer("q", tenant="nobody")


def test_tenant_is_keyword_only():
    app = build_app(provider=Provider(), embedder=FakeEmbedder())
    with pytest.raises(TypeError):
        app.assistant.answer("q", LBL)  # type: ignore[misc]


def test_app_closes_its_clients_as_a_context_manager():
    with build_app(provider=Provider(), embedder=FakeEmbedder()) as app:
        client = app.clients.for_tenant(LBL)
    assert app.closed and client.pool.closed


def test_two_apps_share_nothing():
    a = build_app(Settings(model="small-v1"), Provider(), embedder=FakeEmbedder())
    b = build_app(Settings(model="large-v2"), Provider(), embedder=Embedder())
    a.assistant.answer("q", tenant=LBL)
    assert b.provider.billed == {} and a.clients is not b.clients
    assert b.assistant.answer("q", tenant=LBL) == "answer to '[large-v2] q'"


def test_injected_tests_pass_in_either_order():
    assert run_order_injected([check_with_fake, check_with_real]) == ["fake", "real"]
    assert run_order_injected([check_with_real, check_with_fake]) == ["real", "fake"]


def test_a_fake_needs_no_patching():
    """The same check as the hidden-dependency test above, without monkeypatch: pass the fake in."""
    p = Provider()
    build_app(provider=p, embedder=FakeEmbedder()).assistant.answer("q", tenant=LBL)
    assert p.billed[KEYS[LBL]] == 1


def test_assistant_accepts_anything_with_embed():
    class Counting:
        n = 0

        def embed(self, text):
            Counting.n += 1
            return []

    app = build_app(provider=Provider(), embedder=Counting())
    app.assistant.answer("q", tenant=LBL)
    assert Counting.n == 1


# ================================================================ scope.py: contextvars

def test_a_module_global_mixes_up_concurrent_requests():
    seen = asyncio.run(three_at_once(handle_with_global))
    assert seen == [f"{t} saw tinkertots" for t in (LBL, BB, "tinkertots")]


def test_a_contextvar_keeps_each_request_its_own():
    seen = asyncio.run(three_at_once(handle_with_contextvar))
    assert seen == [f"{t} saw {t}" for t in (LBL, BB, "tinkertots")]


def test_request_scope_puts_the_old_value_back():
    with request_scope(LBL, "r1"):
        with request_scope(BB, "r2"):
            assert current() == Request(BB, "r2")
        assert current().tenant == LBL
    with pytest.raises(RuntimeError, match="no request in scope"):
        current()


def test_request_scope_resets_even_on_error():
    with pytest.raises(ValueError):
        with request_scope(LBL, "r1"):
            raise ValueError("boom")
    with pytest.raises(RuntimeError):
        current()


def test_a_plain_thread_pool_does_not_carry_the_context():
    with request_scope(LBL, "r1"):
        with ThreadPoolExecutor(1) as ex:
            plain = ex.submit(lambda: _tenant_or_none()).result()
            copied = ex.submit(contextvars.copy_context().run, _tenant_or_none).result()
    assert plain is None and copied == LBL


def test_asyncio_to_thread_carries_the_context():
    async def main():
        with request_scope(LBL, "r1"):
            return await asyncio.to_thread(_tenant_or_none)
    assert asyncio.run(main()) == LBL


def _tenant_or_none():
    try:
        return current().tenant
    except RuntimeError:
        return None


# ================================================================ lifespan.py

REQUESTS = [("Where is my order?", LBL), ("Do you ship to Pune?", BB), ("And a refund?", LBL)]


def test_server_answers_every_request_with_the_right_key():
    p = Provider()
    replies, state = run_server(p, REQUESTS)
    assert replies == ["answer to 'Where is my order?'", "answer to 'Do you ship to Pune?'", "answer to 'And a refund?'"]
    assert p.billed == {KEYS[LBL]: 2, KEYS[BB]: 1} and set(state.clients) == {LBL, BB}


def test_two_server_runs_each_get_their_own_clients():
    """The fix for bug 5: clients live as long as the loop's lifespan, so a second asyncio.run() just works."""
    p = Provider()
    _, s1 = run_server(p, REQUESTS)
    _, s2 = run_server(p, REQUESTS)
    assert p.clients == 4 and s1.clients[LBL] is not s2.clients[LBL]


def test_lifespan_closes_its_clients():
    _, state = run_server(Provider(), REQUESTS)
    assert state.clients and all(c.closed for c in state.clients.values())


def test_a_client_kept_past_its_lifespan_says_so():
    _, state = run_server(Provider(), REQUESTS)
    kept = state.clients[LBL]
    with pytest.raises(RuntimeError, match="client is closed"):
        asyncio.run(kept.complete("hi"))


def test_a_client_used_from_another_loop_says_so():
    async def make():
        return AsyncModelClient(Provider(), "k")

    client = asyncio.run(make())
    with pytest.raises(RuntimeError, match="another event loop"):
        asyncio.run(client.complete("hi"))


def test_an_async_client_cant_be_made_outside_a_loop():
    with pytest.raises(RuntimeError):
        AsyncModelClient(Provider(), "k")


def test_concurrent_first_requests_make_one_client_per_tenant():
    p = Provider()

    async def main():
        async with lifespan(p) as state:
            await asyncio.gather(*(state.client(LBL) for _ in range(10)))
            return state
    state = asyncio.run(main())
    assert p.clients == 1 and len(state.clients) == 1


def test_handlers_read_the_tenant_from_the_request_scope():
    p = Provider()

    async def main():
        async with lifespan(p) as state:
            with request_scope(BB, "r9"):
                from singleton.lifespan import answer
                return await answer(state, "q")
    asyncio.run(main())
    assert p.billed == {KEYS[BB]: 1}


# ================================================================ fine.py

def test_get_logger_returns_one_logger_per_name():
    assert logging.getLogger("assistant") is fine.log is logging.getLogger("assistant")
    assert logging.getLogger("assistant.rag").parent is fine.log


def test_missing_is_a_sentinel_distinct_from_none():
    assert fine.setting({"A": None}, "A") is None
    assert fine.setting({}, "A", default=None) is None
    with pytest.raises(KeyError, match="A is not set"):
        fine.setting({}, "A")


def test_missing_survives_pickling_and_reads_well():
    assert pickle.loads(pickle.dumps(fine.MISSING)) is fine.MISSING and repr(fine.MISSING) == "MISSING"


def test_rate_budget_counts_every_thread_exactly():
    budget = fine.RateBudget(limit=50)
    got = stampede(lambda: [budget.take() for _ in range(10)], 8)
    assert sum(sum(g) for g in got) == 50 and budget.used == 50


def test_rate_budget_new_window():
    budget = fine.RateBudget(limit=1)
    assert budget.take() and not budget.take()
    budget.new_window()
    assert budget.take()


def test_module_budget_is_one_per_process():
    from singleton import fine as again
    assert again.BUDGET is fine.BUDGET


def _child_budget():
    return fine.BUDGET.used, fine.BUDGET.pid == os.getpid()


@pytest.mark.skipif(not HAS_FORK, reason="needs fork")
def test_rate_budget_starts_fresh_in_a_forked_child():
    used = fine.BUDGET.used
    fine.BUDGET.take()
    try:
        assert in_fork(_child_budget) == (0, True)
    finally:
        fine.BUDGET.used = used


def test_per_process_makes_one_value():
    made = []
    pp = fine.PerProcess(lambda: made.append(1) or object())
    assert pp.get() is pp.get() and len(made) == 1


def test_per_process_makes_one_value_under_threads():
    made = []

    def slow():
        time.sleep(0.03)
        made.append(1)
        return object()
    pp = fine.PerProcess(slow)
    got = stampede(pp.get, 8)
    assert len(made) == 1 and len({id(g) for g in got}) == 1


@pytest.mark.skipif(not HAS_FORK, reason="needs fork")
def test_per_process_pool_is_new_in_a_forked_child():
    from singleton.demo import _PER_PROCESS
    parent = _PER_PROCESS.get()
    opened_by, child, conns = in_fork(per_process_report)
    assert opened_by == child != os.getpid() and conns != parent.conns


def test_per_process_does_not_keep_its_owner_alive():
    import gc
    import weakref
    pp = fine.PerProcess(object)
    ref = weakref.ref(pp)
    del pp
    gc.collect()
    assert ref() is None


# ================================================================ the demo, and leaving no trace

def test_demo_runs_and_shows_every_bug_and_fix():
    out = run()
    assert "brightbricks' key sk-bb-22c9 never used" in out
    assert "Event loop is closed" in out
    assert "1 client opened, 1 handed out" in out
    assert "one client per tenant: 2 clients" in out
    assert "contextvar:    ['layerbylayer saw layerbylayer'" in out


def test_the_demo_leaves_no_singleton_behind():
    run()
    assert before.LLMClient._instance is None and before.ModelCache._models == {} and before._pool is None
    assert not SingletonMeta._instances and not before.Singleton._instances


def test_nothing_from_an_earlier_test_is_still_here():
    """Run in any order, this passes only because the fixture resets everything: see the module docstring."""
    assert PrintQueue._instance is None and Borg._shared == {} and not before.AsyncLLMClient.instances
    assert factories.get_settings.cache_info().currsize == 0 and not factories.shared_embedder.made
