"""An end-to-end run: three SDKs, three adapters, one interface, and part 3's decorators on top.

    python -m adapter.demo

Time is fake (FakeTime from part 3), so the retries don't wait and the output is the same every run.
"""
from __future__ import annotations

from decorator.decorators import Tracer
from decorator.llm import FakeTime, LLMClient, LLMError, Request
from decorator.stack import build, innermost

from . import before, vendors
from .adapters import ChatCompletionsAdapter, GenerateContentAdapter, MessagesAdapter
from .functional import as_function

QUESTION = "What does the Adapter pattern do?"
ANSWERS = {QUESTION: "It makes an existing object fit the interface your code expects."}
SYSTEM = "Be brief."

# Names your code uses, and what each provider calls them. (Made-up model names: these are fakes.)
MODELS = {
    "chat-completions": {"small": "gpt-fake-mini", "large": "gpt-fake"},
    "messages": {"small": "claude-fake-small", "large": "claude-fake-large"},
    "generate-content": {"small": "gemini-fake-flash", "large": "gemini-fake-pro"},
}


def providers(failures=None, clock=None, latency=0.0, blocked=()):
    """One adapter per SDK, each SDK scripted with `failures[name]` (its own exception types)."""
    failures = failures or {}
    kw = dict(clock=clock, latency=latency)
    return [
        ChatCompletionsAdapter(vendors.ChatCompletionsSDK(ANSWERS, failures.get("chat-completions", ()), **kw),
                               MODELS["chat-completions"]),
        MessagesAdapter(vendors.MessagesSDK(ANSWERS, failures.get("messages", ()), **kw), MODELS["messages"]),
        GenerateContentAdapter(vendors.GenerateContentSDK(ANSWERS, failures.get("generate-content", ()),
                                                          blocked=blocked, **kw), MODELS["generate-content"]),
    ]


# One bad moment per provider, each in that SDK's own words.
SAID = {"chat-completions": "429, Retry-After: 1", "messages": "529 overloaded_error, no Retry-After",
        "generate-content": "429 RESOURCE_EXHAUSTED, retryDelay 2s"}
BAD_MOMENT = {
    "chat-completions": [vendors.OpenAIRateLimitError(retry_after="1")],    # 429, Retry-After: 1
    "messages": [vendors.overloaded()],                                    # 529 overloaded_error, no header
    "generate-content": [vendors.resource_exhausted(retry_delay="2s")],    # 429 RESOURCE_EXHAUSTED, "2s" in details
}


def ask(client: LLMClient) -> str:
    """Code that uses a model. It knows LLMClient and nothing else."""
    r = client.complete(Request(QUESTION, model="small", system=SYSTEM))
    return f"{r.text}  [{r.input_tokens} in, {r.output_tokens} out, {r.finish}]"


def same_question() -> list[str]:
    lines = []
    for client in providers():
        lines.append(f"{client.name:<17} {client.model_for(Request('', model='small')):<18} {ask(client)}")
    return lines


def the_old_way() -> list[str]:
    lines = []
    for name, sdk in (("openai", vendors.ChatCompletionsSDK(ANSWERS)), ("anthropic", vendors.MessagesSDK(ANSWERS)),
                      ("gemini", vendors.GenerateContentSDK(ANSWERS))):
        r = before.ask(name, sdk, QUESTION, system=SYSTEM)
        lines.append(f"{name:<17} {r['text']}")
    return lines


def bad_moments() -> list[str]:
    """Each provider fails once, its own way. Part 3's Tracing and Retrying sit on top, unchanged."""
    lines = []
    clock = FakeTime()
    for adapter in providers(BAD_MOMENT, clock=clock, latency=0.3):
        clock.t, clock.sleeps = 0.0, []
        tracer = Tracer(clock=clock.now)
        client = build(adapter, [("tracing", {"tracer": tracer}),
                                 ("retrying", {"sleep": clock.sleep, "jitter": lambda: 1.0}),
                                 ("tracing", {"tracer": tracer, "name": "attempt"})])
        client.complete(Request(QUESTION, model="small"))
        sdk = innermost(client).sdk
        lines.append(f"{adapter.name}: {SAID[adapter.name]} -> {len(sdk.calls)} SDK calls, "
                     f"waited {', '.join(f'{s:g} s' for s in clock.sleeps)}")
        lines += ["  " + line for line in tracer.tree().splitlines()]
    return lines


def bad_moments_the_old_way() -> list[str]:
    lines = []
    for name, sdk in (("openai", vendors.ChatCompletionsSDK(ANSWERS, BAD_MOMENT["chat-completions"])),
                      ("anthropic", vendors.MessagesSDK(ANSWERS, BAD_MOMENT["messages"])),
                      ("gemini", vendors.GenerateContentSDK(ANSWERS, BAD_MOMENT["generate-content"]))):
        try:
            before.ask(name, sdk, QUESTION)
        except LLMError as e:
            lines.append(f"{name:<10} -> {type(e).__name__:<12} retry_after={getattr(e, 'retry_after', None)}")
    return lines


def honest_refusals() -> list[str]:
    lines = []
    chat, messages, gemini = providers(blocked=["How do I pick a lock?"])
    for client, request in ((messages, Request(QUESTION, temperature=1.5)),
                            (gemini, Request("How do I pick a lock?")),
                            (chat, Request("   "))):
        try:
            client.complete(request)
        except LLMError as e:
            lines.append(f"{client.name:<17} {type(e).__name__}: {e}  (SDK calls: {len(client.sdk.calls)})")
    return lines


def main() -> None:
    print("== 1. one question, three providers, one interface")
    print("\n".join(same_question()))
    print()
    print("== 2. the same question through before.ask")
    print("\n".join(the_old_way()))
    print()
    print("== 3. one bad moment each, with part 3's Tracing and Retrying on top")
    print("\n".join(bad_moments()))
    print()
    print("== 4. the same bad moments through before.ask")
    print("\n".join(bad_moments_the_old_way()))
    print()
    print("== 5. things an adapter should refuse to fudge")
    print("\n".join(honest_refusals()))
    print()
    print("== 6. and back out again: an LLMClient as a plain function, for a library that wants one")
    summarise = as_function(providers()[1], model="small", system=SYSTEM)
    print(f"{summarise.__name__}({QUESTION!r}) -> {summarise(QUESTION)!r}")


if __name__ == "__main__":
    main()
