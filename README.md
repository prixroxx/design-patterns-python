# Design pattern series: the code

Runnable Python for the [Design pattern series](https://prashantupadhyay.com/series/design-patterns/)
on PrashantUpadhyay.com. One folder per pattern, plain Python 3.10+, no dependencies except
`pytest` for the tests.

| Part | Pattern | Folder | Post |
| --- | --- | --- | --- |
| 1 | Strategy | `strategy/` | [Strategy, or how to stop writing `elif mode ==`](https://prashantupadhyay.com/blog/strategy-pattern-python/) |
| 2 | Observer | `observer/` | [Observer, or how to let an agent talk without knowing who listens](https://prashantupadhyay.com/blog/observer-pattern-python/) |

## Run it

```bash
git clone https://github.com/prixroxx/design-patterns-python
cd design-patterns-python
python -m strategy.demo        # compares four chunking strategies on one question
python -m observer.demo        # one agent run, four observers, then a budget stop
python -m pip install pytest   # once
python -m pytest -q            # 93 tests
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
