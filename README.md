# Design pattern series: the code

Runnable Python for the [Design pattern series](https://prashantupadhyay.com/series/design-patterns/)
on PrashantUpadhyay.com. One folder per pattern, plain Python 3.10+, no dependencies except
`pytest` for the tests.

| Part | Pattern | Folder | Post |
| --- | --- | --- | --- |
| 1 | Strategy | `strategy/` | [Strategy, or how to stop writing `elif mode ==`](https://prashantupadhyay.com/blog/strategy-pattern-python/) |

## Run it

```bash
git clone https://github.com/prixroxx/design-patterns-python
cd design-patterns-python
python -m strategy.demo        # compares four chunking strategies on one question
python -m pip install pytest   # once
python -m pytest -q            # 45 tests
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
