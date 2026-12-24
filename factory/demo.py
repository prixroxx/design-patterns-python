"""An end-to-end run: one assistant, four families of parts, and three ways the old code goes wrong.

    python -m factory.demo

Everything is offline and deterministic: the cloud is a FakeCloud, the models are stand-ins.
"""
from __future__ import annotations

from . import before
from .app import LocalRagApp
from .parts import FakeCloud
from .rag import DOCS, Assistant
from .settings import Settings
from .stacks import build_stack

QUESTION = "How hot should the nozzle be for PETG?"
KEY = "sk-demo"


def attempt(fn) -> str:
    """Run fn and describe what happened: its result, or the exception it raised."""
    try:
        return f"ok: {fn()}"
    except Exception as e:  # noqa: BLE001 - this is a demo of failures
        return f"{type(e).__name__}: {e}"


def factory_method() -> list[str]:
    app = LocalRagApp()
    app.ingest(DOCS)
    a = app.ask(QUESTION)
    return [f"LocalRagApp -> {app.model!r}, {app.embedder!r}, {app.store!r}", f"  {a.text}  {list(a.sources)}"]


def one_assistant_four_families() -> list[str]:
    lines = []
    for env in ("test", "dev", "staging", "prod"):
        cloud = FakeCloud()
        stack = build_stack(Settings(env=env, api_key=KEY), cloud=cloud)
        assistant = Assistant(stack)
        assistant.ingest(DOCS)
        a = assistant.answer(QUESTION)
        lines.append(stack.describe())
        lines.append(f"  {a.text}  {list(a.sources)}  cloud requests: {len(cloud.requests)}")
    return lines


def staging_with_one_variable() -> list[str]:
    environ = {"APP_ENV": "staging", "LLM_API_KEY": KEY}
    cloud = FakeCloud()
    old = before.Assistant(environ, cloud)
    lines = [f"before.py, APP_ENV=staging: {old.model!r} + {old.embedder!r} + {old.store!r}",
             f"  startup: fine.  first question: {attempt(lambda: old.answer(QUESTION).text)}"]
    stack = build_stack(Settings.from_env(environ), cloud=FakeCloud())
    lines.append(f"factory,   APP_ENV=staging -> {stack.describe()}")
    return lines


def a_typo() -> list[str]:
    environ = {"APP_ENV": "prdo", "ENV": "prdo", "LLM_API_KEY": KEY}
    old = before.Assistant(environ, FakeCloud())
    return [f"before.py, APP_ENV=prdo: {old.model!r} + {old.store!r}",
            f"factory,   APP_ENV=prdo: {attempt(lambda: build_stack(Settings.from_env(environ), cloud=FakeCloud()))}"]


def an_embedder_upgrade() -> list[str]:
    cloud = FakeCloud()  # last month: production's index was built with embed-v1
    Assistant(build_stack(Settings(env="prod", api_key=KEY), cloud=cloud)).ingest(DOCS)
    v1 = {"APP_ENV": "prod", "ENV": "prod", "LLM_API_KEY": KEY}
    v2 = {**v1, "EMBED_MODEL": "embed-v2"}  # today: someone upgrades the embedder
    right = before.Assistant(v1, cloud).answer(QUESTION)
    wrong = before.Assistant(v2, cloud).answer(QUESTION)
    return [f"before.py, embed-v1 (matches the index): {right.text}  {list(right.sources)}",
            f"before.py, embed-v2 (same length, other model): {wrong.text}  {list(wrong.sources)}",
            f"factory,   embed-v2: {attempt(lambda: build_stack(Settings.from_env(v2), cloud=cloud))}"]


def main() -> None:
    sections = [
        ("Factory Method: the subclass picks the parts", factory_method),
        ("Abstract Factory: one assistant, four families", one_assistant_four_families),
        ("Bug 1: APP_ENV=staging and nothing else", staging_with_one_variable),
        ("Bug 2: a typo in APP_ENV", a_typo),
        ("And the quiet one: a new embedder, an old index", an_embedder_upgrade),
    ]
    for title, fn in sections:
        print(f"== {title}")
        for line in fn():
            print(line)
        print()


if __name__ == "__main__":
    main()
