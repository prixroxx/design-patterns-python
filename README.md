# Design pattern series: the code

Runnable Python for the [Design pattern series](https://prashantupadhyay.com/series/design-patterns/)
on PrashantUpadhyay.com. One folder per pattern, plain Python 3.10+, no dependencies except
`pytest` for the tests.

| Part | Pattern | Folder | Post |
| --- | --- | --- | --- |
| 1 | Strategy | `strategy/` | [Strategy, or how to stop writing `elif mode ==`](https://prashantupadhyay.com/blog/strategy-pattern-python/) |
| 2 | Observer | `observer/` | [Observer, or how to let an agent talk without knowing who listens](https://prashantupadhyay.com/blog/observer-pattern-python/) |
| 3 | Decorator | `decorator/` | [Decorator, or how to add retries, caching and tracing without touching the client](https://prashantupadhyay.com/blog/decorator-pattern-python/) |

## Run it

```bash
git clone https://github.com/prixroxx/design-patterns-python
cd design-patterns-python
python -m strategy.demo        # compares four chunking strategies on one question
python -m observer.demo        # one agent run, four observers, then a budget stop
python -m decorator.demo       # one LLM client in three layers, in two orders
python -m pip install pytest   # once
python -m pytest -q            # 152 tests
```

## Part 1: Strategy

Swappable chunking strategies for a RAG ingestion pipeline. Read the files in this order:

1. `strategy/before.py`: the `if/elif` version we start from.
2. `strategy/chunking.py`: the `ChunkingStrategy` protocol and four strategies (fixed windows,
   sentences, markdown sections, and a plain function wrapped with `@strategy`).
3. `strategy/pipeline.py`: the context, `Ingestor`, which uses any strategy it's given.
4. `strategy/registry.py`: picking a strategy from config or from the file type.
5. `strategy/demo.py`: an end-to-end run.
6. `tests/test_strategy.py`: one contract test run against every strategy, a fake strategy for
   testing the context, and the characterisation test that caught a bug in `before.py`.

## Part 2: Observer

One streaming agent run, watched by a terminal UI, a JSONL trace, a cost meter and a budget guard,
none of which the agent knows about. Read the files in this order:

1. `observer/classic.py`: the textbook version, a 3D print job and three observers (pull model).
2. `observer/before.py`: the agent loop we start from, with every watcher wired in by hand.
3. `observer/events.py`: what happened, as frozen dataclasses (push model).
4. `observer/bus.py`: `EventBus`, with type filtering, cancellable subscriptions, error isolation,
   ordered re-entrant publishing and optional weak references.
5. `observer/agent.py`: a scripted streaming model, a `CancelToken`, and the `Agent` that publishes.
6. `observer/observers.py`: `ConsoleStream`, `JsonlTrace`, `CostMeter`, `BudgetGuard`, `Recorder`.
7. `observer/bridge.py`: `AsyncBridge`, handing events to an asyncio consumer such as an SSE handler.
8. `observer/demo.py`: an end-to-end run.
9. `tests/test_observer.py`: the event-sequence contract, the bus's delivery rules, the async bridge,
   and the characterisation tests that found two bugs in `before.py`.

## Part 3: Decorator

One LLM client wrapped in retries, caching and tracing, without changing a line of it, and
what changes when you change the order. Read the files in this order:

1. `decorator/classic.py`: the textbook version, a printed toy with finishes stacked on it.
2. `decorator/before.py`: one client class with retries, caching and tracing behind flags.
3. `decorator/llm.py`: the component: `Request`, `Response`, the `LLMClient` protocol, a `FakeLLM`
   that can be told to fail, and a `FakeTime` so retries don't wait.
4. `decorator/decorators.py`: `ClientDecorator` (forwarding), `Retrying` (backoff, jitter,
   Retry-After, streams), `Caching` (whole-request keys, deterministic only) and `Tracing` (nested spans).
5. `decorator/stack.py`: `build()` a stack from config, and `layers()`, `find()` and `innermost()`
   to look inside one.
6. `decorator/functional.py`: Python's `@decorator` syntax, `functools.wraps`, and runtime `wrap()`.
7. `decorator/demo.py`: an end-to-end run in two orders.
8. `tests/test_decorator.py`: one contract run against every stack, each layer's rules, the
   forwarding trap, what order changes, and the characterisation tests that found two bugs in
   `before.py`.
