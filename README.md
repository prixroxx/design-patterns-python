# Design pattern series: the code

Runnable Python for the [Design pattern series](https://prashantupadhyay.com/series/design-patterns/)
on PrashantUpadhyay.com. One folder per pattern, plain Python 3.10+, no dependencies except
`pytest` for the tests.

| Part | Pattern | Folder | Post |
| --- | --- | --- | --- |
| 1 | Strategy | `strategy/` | [Strategy, or how to stop writing `elif mode ==`](https://prashantupadhyay.com/blog/strategy-pattern-python/) |
| 2 | Observer | `observer/` | [Observer, or how to let an agent talk without knowing who listens](https://prashantupadhyay.com/blog/observer-pattern-python/) |
| 3 | Decorator | `decorator/` | [Decorator, or how to add retries, caching and tracing without touching the client](https://prashantupadhyay.com/blog/decorator-pattern-python/) |
| 4 | Adapter | `adapter/` | [Adapter, or how to put three model providers behind one interface](https://prashantupadhyay.com/blog/adapter-pattern-python/) |
| 5 | Factory Method and Abstract Factory | `factory/` | [Factory Method and Abstract Factory, or how to build parts that belong together](https://prashantupadhyay.com/blog/factory-patterns-python/) |
| 6 | Chain of Responsibility | `chain_of_responsibility/` | [Chain of Responsibility, or how to stop a message without knowing who will](https://prashantupadhyay.com/blog/chain-of-responsibility-python/) |
| 7 | Command | `command/` | [Command, or how to make an agent's tool calls things you can hold](https://prashantupadhyay.com/blog/command-pattern-python/) |
| 8 | Template Method | `template_method/` | [Template Method, or how to keep the steps fixed and the scoring yours](https://prashantupadhyay.com/blog/template-method-pattern-python/) |
| 9 | State | `state/` | [State, or how to stop a cancelled agent run from refunding anyone](https://prashantupadhyay.com/blog/state-pattern-python/) |
| 10 | Composite | `composite/` | [Composite, or how to treat a team of agents like a single tool](https://prashantupadhyay.com/blog/composite-pattern-python/) |
| 11 | Facade and Proxy | `facade_proxy/` | [Facade and Proxy, or how to put one object in front of a lot of trouble](https://prashantupadhyay.com/blog/facade-and-proxy-python/) |
| 12 | Builder | `builder/` | [Builder, or how to stop passing fourteen arguments in the right order](https://prashantupadhyay.com/blog/builder-pattern-python/) |
| 13 | Singleton | `singleton/` | [Singleton, or why you mostly don't want one](https://prashantupadhyay.com/blog/singleton-pattern-python/) |
| 14 | The other eight: Bridge, Flyweight, Prototype, Iterator, Mediator, Memento, Visitor, Interpreter | `remaining/` | [The other eight, briefly, or the patterns you already use without the names](https://prashantupadhyay.com/blog/remaining-gof-patterns-python/) |

That's the whole series: with part 14, all 23 Gang of Four patterns have a folder here.

## Run it

```bash
git clone https://github.com/prixroxx/design-patterns-python
cd design-patterns-python
python -m strategy.demo        # compares four chunking strategies on one question
python -m observer.demo        # one agent run, four observers, then a budget stop
python -m decorator.demo       # one LLM client in three layers, in two orders
python -m adapter.demo         # three provider SDKs behind one interface, with part 3's layers on top
python -m factory.demo         # one assistant, four families of parts, three bugs
python -m chain_of_responsibility.demo   # four support messages through a chain of guardrails
python -m command.demo         # an agent's tool calls as commands: approve, retry, roll back, undo, replay
python -m template_method.demo # three evals on one harness, the old scripts, then scoring two ways
python -m state.demo           # an agent run's lifecycle: five stories, a late yes refused, a restart
python -m composite.demo       # a lesson-planning team of agents and tools, run, priced and listed as one
python -m facade_proxy.demo    # one-call RAG answers, a lazy, rate-limited model, and a burst of eight
python -m builder.demo         # chat requests built step by step and checked once, a prompt trimmed to a budget
python -m singleton.demo       # five singleton bugs (keys, races, leaks, fork, event loops), then the fixes
python -m remaining.demo       # the other eight, one short run each (or name one: remaining.demo mediator)
python -m pip install pytest   # once
python -m pytest -q            # 1031 tests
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

## Part 4: Adapter

Three model SDKs with three different APIs, behind the `LLMClient` interface from part 3, so
every decorator from part 3 works on all of them. Read the files in this order:

1. `adapter/classic.py`: the textbook version, a kid's turtle programs driving a robot kit that
   counts wheel steps and quarter turns (object adapter and class adapter).
2. `adapter/vendors.py`: the adaptees, three fake SDKs shaped like Chat Completions, Messages and
   Generate Content, each with its own requests, replies and exceptions.
3. `adapter/before.py`: one function with a branch per provider.
4. `adapter/adapters.py`: `ChatCompletionsAdapter`, `MessagesAdapter`, `GenerateContentAdapter`,
   the shared error table (`classify`), `AdaptedResponse`, `Blocked` and `AuthError`.
5. `adapter/functional.py`: function adapters, both ways (`FunctionClient` and `as_function`).
6. `adapter/demo.py`: an end-to-end run, including one bad moment per provider retried by part 3's
   `Retrying`.
7. `tests/test_adapter.py`: one contract run against every adapter, each adapter's translation of
   requests, replies and errors, the stack from part 3 on top, and the characterisation tests that
   found two bugs in `before.py`.

## Part 5: Factory Method and Abstract Factory

One RAG assistant, and the matched sets of parts (chat model, embedder, vector store, reranker) it
runs on in tests, on a laptop, in staging and in production. Read the files in this order:

1. `factory/classic.py`: the textbook versions, a toy workshop (Factory Method) and themed learning
   kits (Abstract Factory).
2. `factory/before.py`: three helpers that each pick a part from the environment, and disagree.
3. `factory/parts.py`: the products: `ChatModel`, `Embedder`, `VectorStore`, `Reranker`, a `Space`
   that says which model made a vector, fakes of each, and a `FakeCloud`.
4. `factory/rag.py`: the code that uses the parts, and the `Assistant`.
5. `factory/app.py`: Factory Method: `RagApp` leaves "which class?" to its subclasses, and the
   `__init__` trap.
6. `factory/settings.py`: configuration read once, with a classmethod factory, `Settings.from_env`.
7. `factory/stacks.py`: Abstract Factory: `StackFactory`, four families, a registry, and the check
   that a stack's parts belong together.
8. `factory/pythonic.py`: the same ideas with functions, and registering with `__init_subclass__`.
9. `factory/demo.py`: an end-to-end run.
10. `tests/test_factory.py`: one contract run against every family, the registry's rules, the
    `__init__` trap, and the characterisation tests that found two bugs in `before.py` (and a
    third, quieter one).

## Part 6: Chain of Responsibility

Input guardrails for a support bot as a line of small handlers: each one passes a message on
(changed or not) or stops it there with a decision. Read the files in this order:

1. `chain_of_responsibility/classic.py`: the textbook version, a four-year-old's question passed
   along until someone can answer it.
2. `chain_of_responsibility/before.py`: every guardrail in one function, with three bugs.
3. `chain_of_responsibility/turns.py`: `Turn` (what travels down), `Action` and `Decision` (what comes back).
4. `chain_of_responsibility/checks.py`: plain functions for finding PII and scoring prompt injection.
5. `chain_of_responsibility/guards.py`: `Guard` (the handler base, with a fail-closed or fail-open
   policy), `LengthLimit`, `PIIScrub`, `InjectionCheck`, `TopicPolicy`, and `Audit`, which works on the way back.
6. `chain_of_responsibility/chain.py`: `link()`, `build()` from config, and `run_list()`, the same
   chain as a plain list and a loop.
7. `chain_of_responsibility/assistant.py`: the app: input chain, model, output chain, hand-offs to a person.
8. `chain_of_responsibility/demo.py`: an end-to-end run, and what happens when a guard breaks.
9. `tests/test_chain_of_responsibility.py`: one contract for every guard, a spy at the end of the
   chain, tests that pin the order and the failure policy, and the characterisation tests that found
   three bugs in `before.py`.

## Part 7: Command

An agent's tool calls as command objects: requests you can preview, queue until a person says yes,
retry without paying twice, roll back when a plan fails halfway, undo, log and replay. Read the files
in this order:

1. `command/classic.py`: the textbook version, a rangoli on a dot grid with undo, redo and a
   five-dot flower macro.
2. `command/before.py`: the tool-calling loop we start from: `getattr`, a retry loop and a `dry_run`
   flag every tool has to remember, with three bugs.
3. `command/shop.py`: the receiver, a small workshop with orders, stock, tickets, an outbox and a
   payment gateway that honours idempotency keys and can be told to time out after paying.
4. `command/commands.py`: `Command` (frozen dataclasses with an id that doubles as the idempotency
   key), the six tools, `Done` receipts with mementos for undo, the tool schemas generated from the
   classes, and `from_tool_call`, which checks a model's tool call before it becomes a command.
5. `command/runner.py`: the invoker: `Policy` (auto, ask a person, or deny), `check_plan` (steps that
   can't be undone go last), `Runner` (queue, approval, retries, rollback, undo) and `Journal` (JSONL,
   `committed` and `replay`).
6. `command/demo.py`: an end-to-end run, with the same tool calls through `before.py` for comparison.
7. `tests/test_command.py`: one contract run against every command (undo puts things back,
   retry-safe means twice is once), the policy, plans, retries, rollback, the journal, and the
   characterisation tests that found three bugs in `before.py`.

## Part 8: Template Method

An evaluation harness for the support bot: the steps of an eval run (render the prompt, call the
model with fixed settings, parse, score, aggregate) live in one base class, and each eval fills in
only what differs. Then the same skeleton with the scoring passed in, for when that's the better fit.
Read the files in this order:

1. `template_method/classic.py`: the textbook version, a science morning that always goes question,
   guess, set up, watch, why, tidy up.
2. `template_method/before.py`: three copy-pasted eval scripts that have drifted apart, with three bugs.
3. `template_method/models.py`: `Case`, and `FakeModel`, which records every call and gets less
   predictable when you turn the temperature up.
4. `template_method/harness.py`: `EvalHarness`, whose `run` is the template method: fixed steps,
   two primitive operations (`render`, `score`), hooks (`parse`, `passes`, `aggregate`, `before_run`,
   `on_result`, `after_run`), and a guard that stops a subclass overriding `run`.
5. `template_method/evals.py`: `ExactMatchQA`, `JsonExtraction` and `SummaryCoverage`.
6. `template_method/composed.py`: scorers as strategies (`exact`, `key_points`, `fields`, `Judge`),
   `ScoredEval` and `evaluate()`: Template Method for the skeleton, Strategy for the scoring.
7. `template_method/demo.py`: an end-to-end run, the old scripts on the same data, and one set scored two ways.
8. `tests/test_template_method.py`: one contract for every eval, a spy that records the order of the
   steps, the skeleton's rules, and the characterisation tests that found three bugs in `before.py`.

## Part 9: State

An agent run's lifecycle (planning, acting, waiting for a human, done) as state objects. Each state
decides which events it takes and what comes next, so a late approval, a stale flag or a planner that
never stops can't sneak through. Read the files in this order:

1. `state/classic.py`: the textbook version, a 3D printer that heats, prints, pauses for a new spool
   and finishes, and ignores the button when it should.
2. `state/before.py`: the agent loop we start from, a `status` string and an `if` in every method,
   with three bugs.
3. `state/tools.py`: the tools: a small workshop with orders, refunds (with idempotency keys) and an outbox.
4. `state/actions.py`: `Think`, `ToolCall` and `Finish`, and two planners that stand in for the model.
5. `state/states.py`: `State` and the four states. `Working` holds the step budget for the two that
   do work; `WaitingForHuman` holds the one action it's waiting on; `Done` refuses everything.
6. `state/agent.py`: `AgentRun`, the context: events in, transitions out, subscribers, and a JSON
   snapshot to restore from after a restart.
7. `state/table.py`: the same lifecycle as a transition table: checked, drawn as Mermaid, and a
   tiny machine that runs on the table alone.
8. `state/demo.py`: five stories through the state machine, the same stories through `before.py`,
   and a restart in the middle of one.
9. `tests/test_state.py`: every state against every event, the table checked against the classes,
   each state's rules, snapshots, and the characterisation tests that found three bugs in `before.py`.

## Part 10: Composite

A homeschool lesson planner made of agents, sub-agents and tools, which runs, prices and lists itself
as one thing: a parent agent calls a whole team exactly as it calls a tool. Read the files in this order:

1. `composite/classic.py`: the textbook version, a 3D printing kit made of parts and sub-assemblies.
2. `composite/before.py`: an orchestrator with an isinstance ladder per operation, and three bugs.
3. `composite/parts.py`: `Spec` (what a parent sees), `Usage` and `Result` (what comes back, for the whole
   subtree), `Budget` and `Context` (what's passed down), and `Component`, the one interface.
4. `composite/tools.py`: `Tool`, the leaf, which reads its `Spec` off a plain function.
5. `composite/agents.py`: `Composite` (children, no twins, no loops), `Agent` (a model in a loop that is also
   a tool to its parent), `Parallel` (no model, every child, one join), and `ScriptedPlanner`.
6. `composite/tree.py`: operations over any tree, written once: `render`, `inventory` (by path), `find`,
   `validate` and `rollup`.
7. `composite/lesson.py`: the team, its tools and the scripts its pretend models follow.
8. `composite/demo.py`: an end-to-end run, the same team in `before.py`, and a budget that runs out four levels down.
9. `tests/test_composite.py`: one contract for every kind of node, roll-up and budget tests, a new kind of
   node that needs no change to `tree.py`, and the characterisation tests that found three bugs in `before.py`.

## Part 11: Facade and Proxy

A support bot's retrieval-augmented answers behind one call (the facade), and its model behind a
stand-in that makes it on first use and keeps the whole process under the provider's rate limit
(the proxy). Read the files in this order:

1. `facade_proxy/classic.py`: the textbook versions, a 3D printer's print button and Dad's TV remote.
2. `facade_proxy/before.py`: two entry points that each wire up retrieval by hand, with three bugs.
3. `facade_proxy/parts.py`: the subsystem: chunker, `HashEmbedder`, `MemoryStore` (with a metadata
   filter), `KeywordReranker`, `PromptBuilder`, `cited()` and the `Model` protocol.
4. `facade_proxy/provider.py`: a `FakeClock`, and a provider that is slow to start and allows five
   requests in any second.
5. `facade_proxy/facade.py`: `RagService`, with `ask(question, *, tenant)`, `retrieve()` and `add()`,
   and `build()`, the one place the parts are chosen.
6. `facade_proxy/proxy.py`: `TokenBucket` and `ModelProxy`: lazy, thread-safe creation of the real
   model, and waiting or raising when the bucket is empty.
7. `facade_proxy/pythonic.py`: a generic `__getattr__` proxy, the dunder trap, and `cached_property`.
8. `facade_proxy/demo.py`: an end-to-end run, then the same burst through `before.py`.
9. `tests/test_facade_proxy.py`: the facade's tenant guarantee, substitutability of the proxy,
   a threaded test that the model is made once, bucket sizing against the provider's limit, and the
   characterisation tests that found three bugs in `before.py`.

## Part 12: Builder

Chat requests to a model provider, built one named step at a time and checked as a whole before
anything is sent, and the retrieval prompt inside them, built from sections to fit a token
budget. Read the files in this order:

1. `builder/classic.py`: the textbook version, one toy elephant design turned into a print plate
   and into an assembly card for a four-year-old, by two builders and the same director.
2. `builder/before.py`: a request class whose constructor grew to fourteen arguments, with four bugs.
3. `builder/provider.py`: a fake provider that checks payloads like a real one (one problem at a
   time, at send time), its three models, a scripted model, and a client with timeouts and retries.
4. `builder/request.py`: the product, `ChatRequest`, frozen all the way down, and its JSON.
5. `builder/builder.py`: `RequestBuilder`: steps that check their own argument, and `build()`,
   which checks the combinations and reports every problem at once.
6. `builder/presets.py`: the director's job as functions that hand back a fresh, configured builder.
7. `builder/prompt.py`: `PromptBuilder`: sections in any order, a prompt that fits a token budget out,
   with a log of what was trimmed.
8. `builder/pythonic.py`: keyword-only frozen dataclasses and `dataclasses.replace()`, before you need a builder.
9. `builder/demo.py`: an end-to-end run, then the same jobs through `before.py`.
10. `tests/test_builder.py`: steps and combinations, "anything the provider would refuse, `build()`
    refuses first", copies and the shared-builder trap, the trimming order, and the
    characterisation tests that found four bugs in `before.py`.

## Part 13: Singleton

Why you mostly don't want a Singleton in Python, and what to use instead. A multi-tenant support
assistant built on four singletons, the five bugs they cause, and the same assistant with settings
as a value, a composition root, contextvars and a lifespan. Read the files in this order:

1. `singleton/classic.py`: the textbook shapes with the house's one print queue: `__new__` (and the
   `__init__` trap), a metaclass, a class decorator, and Borg.
2. `singleton/provider.py`: fakes for what the singletons hold: a provider that bills by API key, a
   client per key, a connection pool that remembers its process, an embedder.
3. `singleton/before.py`: the assistant on singletons, with five bugs: the second tenant billed to
   the first tenant's key, a racy lazy start that makes eight clients, state that leaks between
   tests, a pool shared across a fork, and an async client bound to a closed event loop.
4. `singleton/settings.py`: settings as a frozen dataclass built from a mapping.
5. `singleton/factories.py`: the module as the singleton, `functools.cache` factories (and why
   they can run twice), and `once`, which can't.
6. `singleton/container.py`: a composition root, `build_app()`, with one client per tenant.
7. `singleton/scope.py`: per-request scope with `contextvars`, next to the global that mixes requests up.
8. `singleton/lifespan.py`: async clients opened and closed with the event loop's lifespan.
9. `singleton/fine.py`: the single instances that are fine: loggers, a sentinel, a fork-aware
   process-wide budget, and `PerProcess`.
10. `singleton/demo.py`: an end-to-end run, bugs first, then fixes.
11. `tests/test_singleton.py`: the classic shapes' quirks, characterisation tests for the five bugs,
    threaded and forked tests for the fixes, and an autouse fixture that leaves no singleton behind.

## Part 14: the other eight

The eight Gang of Four patterns the series hadn't covered, briefly, one module each, with a small
AI-flavoured example and the old version it replaces at the bottom of each file. Read the files in this order:

1. `remaining/bridge.py`: two model providers and three transports (HTTP, in-process, a recorded
   cassette for tests): five classes instead of six, and a cassette keyed on the whole payload.
2. `remaining/flyweight.py`: one frozen `Token` per distinct word, shared by every chunk of an index,
   and what goes wrong when shared objects can still be changed.
3. `remaining/prototype.py`: a configured support agent copied per conversation, with `deepcopy` and a
   memo that shares the client, and frozen eval cases copied with `dataclasses.replace`.
4. `remaining/iterator.py`: a paginated document API walked by a class, then by a generator; an
   iterable that can be walked twice; lazy batches; and a token stream that closes when you stop early.
5. `remaining/mediator.py`: a planner, a researcher, a writer and a critic that only know the room,
   which routes their messages, keeps the transcript and stops a loop at a turn limit.
6. `remaining/memento.py`: an agent's conversation saved before a risky step, rolled back after a dead
   end, and restored from JSON after a restart.
7. `remaining/visitor.py`: a help-centre page as a tree, with visitors for Markdown and retrieval chunks,
   then the same idea with `functools.singledispatch` and `match`.
8. `remaining/interpreter.py`: a small filter language for retrieval metadata: a parser, one class per
   rule, the tenant rule wrapped round the user's tree, and a second interpretation for a vector store.
9. `remaining/demo.py`: one short run per pattern.
10. `tests/test_remaining.py`: a few tests per pattern (its promise, its trap) and the characterisation
    tests for the eight old versions.
