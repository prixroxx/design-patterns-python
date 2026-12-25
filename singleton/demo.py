"""An end-to-end run: the singleton assistant's five bugs, then the same assistant without singletons.

    python -m singleton.demo

The race uses real threads and a real 50 ms warm-up, so its counts can differ a little from run
to run. The fork step needs a platform with fork (Linux, macOS); elsewhere it's skipped.
"""
from __future__ import annotations

import asyncio
import multiprocessing
import os
import threading

from . import before, classic, factories, fine
from .container import build_app
from .lifespan import run_server
from .provider import Embedder, FakeEmbedder, Provider
from .scope import handle_with_contextvar, handle_with_global, three_at_once
from .settings import Settings

TENANTS = ("layerbylayer", "brightbricks")


# ---------------------------------------------------------------- two little "tests", for the leak

def check_with_fake() -> str:
    """A test that wants a fast fake embedder, and puts it where the code looks."""
    before.ModelCache().put("embedder", FakeEmbedder())
    return before.ModelCache().get("embedder").name


def check_with_real() -> str:
    """A test that expects the real embedder."""
    return before.ModelCache().get("embedder").name


def run_order(order: list) -> list[str]:
    """Run the little tests in one process, in this order, the way a test runner would."""
    before.ModelCache._models.clear()
    seen = [t() for t in order]
    before.ModelCache._models.clear()
    return seen


def run_order_injected(order: list) -> list[str]:
    """The same two tests, each building its own app with what it wants."""
    seen = []
    for t in order:
        emb = FakeEmbedder() if t is check_with_fake else Embedder()
        seen.append(build_app(embedder=emb).assistant.embedder.name)
    return seen


def race_once(n: int = 8, warmup: float = 0.05) -> tuple[int, int]:
    """n threads ask once() for the client at the same moment."""
    p = Provider(warmup=warmup)
    get = factories.once(lambda: before.ModelClient(p, p.key_for("layerbylayer")))
    gate = threading.Barrier(n)
    got = []

    def call() -> None:
        gate.wait()
        got.append(get())

    threads = [threading.Thread(target=call) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return p.clients, len({id(g) for g in got})


def fork_report(target) -> tuple[int, int, list[int]] | None:
    if "fork" not in multiprocessing.get_all_start_methods():
        return None
    with multiprocessing.get_context("fork").Pool(1) as pool:
        return pool.apply(target)


_PER_PROCESS = fine.PerProcess(before.ConnectionPool)


def per_process_report() -> tuple[int, int, list[int]]:
    pool = _PER_PROCESS.get()
    return pool.pid, os.getpid(), list(pool.conns)


def run() -> str:
    out = ["== the textbook shapes (classic.py)", classic.main(), ""]

    out.append("== the assistant on singletons (before.py)")
    before.reset_for_tests()
    saved = before.PROVIDER
    before.PROVIDER = p = Provider()
    for t in TENANTS:
        before.answer("Where is my order?", t)
    out.append(f"1. two shops asked; billed: {dict(p.billed)}  (brightbricks' key {p.key_for('brightbricks')} never used)")
    before.PROVIDER = saved
    before.reset_for_tests()

    made, distinct = before.race()
    out.append(f"2. eight threads at start-up: {made} clients opened, {distinct} different 'singletons' handed out")

    a = run_order([check_with_fake, check_with_real])
    b = run_order([check_with_real, check_with_fake])
    out.append(f"3. leak: fake test first -> real test sees {a[1]!r}; real test first -> real test sees {b[0]!r}")
    os.environ["ASSISTANT_MODEL"] = "small-v1"
    first = before.Settings().model
    os.environ["ASSISTANT_MODEL"] = "large-v2"
    out.append(f"   Settings: model {first!r}, environment changed to 'large-v2', Settings().model still {before.Settings().model!r}")
    del os.environ["ASSISTANT_MODEL"]
    before.reset_for_tests()

    before.get_pool()
    rep = fork_report(before.pool_report)
    if rep:
        out.append(f"4. forked child {rep[1]} got the pool opened by {rep[0]} (parent {os.getpid()}): connections {rep[2]}")
    else:
        out.append("4. fork: not available on this platform")
    before.reset_for_tests()

    out.append(f"5. first asyncio.run: {asyncio.run(before.answer_stream('hello'))}")
    try:
        asyncio.run(before.answer_stream("hello again"))
    except RuntimeError as e:
        out.append(f"   second asyncio.run: RuntimeError: {e}")
    before.reset_for_tests()
    out.append("")

    out.append("== the same assistant without singletons")
    with build_app(Settings(model="small-v1"), Provider(), embedder=FakeEmbedder()) as app:
        for t in TENANTS:
            app.assistant.answer("Where is my order?", tenant=t)
        out.append(f"1. one client per tenant: {len(app.clients)} clients, billed: {dict(app.provider.billed)}")
    made, distinct = race_once()
    out.append(f"2. eight threads through once(): {made} client opened, {distinct} handed out")
    a = run_order_injected([check_with_fake, check_with_real])
    b = run_order_injected([check_with_real, check_with_fake])
    out.append(f"3. injected: fake first -> {a}; real first -> {b}")
    _PER_PROCESS.get()
    rep = fork_report(per_process_report)
    if rep:
        out.append(f"4. PerProcess: forked child {rep[1]} made its own pool (opened by {rep[0]}): connections {rep[2]}")
    pr = Provider()
    r1, _ = run_server(pr, [("Where is my order?", "layerbylayer"), ("Do you ship to Pune?", "brightbricks")])
    r2, s2 = run_server(pr, [("And now?", "layerbylayer")])
    out.append(f"5. two server runs, two event loops: {len(r1) + len(r2)} answers, {pr.clients} clients opened, "
               f"last run's clients closed: {all(c.closed for c in s2.clients.values())}")
    out.append("")
    out.append("== per-request scope: three shops in flight at once")
    out.append(f"   module global: {asyncio.run(three_at_once(handle_with_global))}")
    out.append(f"   contextvar:    {asyncio.run(three_at_once(handle_with_contextvar))}")
    return "\n".join(out)


if __name__ == "__main__":
    print(run())
