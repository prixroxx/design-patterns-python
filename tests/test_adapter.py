"""Tests for part 4: Adapter. Run with `python -m pytest -q`."""
import pytest

from adapter import before, vendors
from adapter.adapters import (
    AdaptedResponse,
    AuthError,
    Blocked,
    ChatCompletionsAdapter,
    GenerateContentAdapter,
    MessagesAdapter,
    classify,
    seconds,
)
from adapter.classic import (
    StepKit,
    StepKitAdapter,
    StepKitRobot,
    TurtleBot,
    square,
    to_quarter_turns,
)
from adapter.demo import ANSWERS, BAD_MOMENT, MODELS, QUESTION, SYSTEM, main, providers
from adapter.functional import FunctionClient, as_function
from decorator.decorators import Caching, Retrying, Tracer
from decorator.llm import (
    BadRequest,
    FakeTime,
    LLMClient,
    LLMError,
    RateLimited,
    Request,
    Response,
    TransientError,
)
from decorator.stack import build, find

Q = Request(QUESTION, model="small", system=SYSTEM)


def no_sleep(_seconds):
    pass


# ---------------------------------------------------------------- the classic GoF version

def test_classic_adapter_drives_the_kit_with_the_old_program():
    kit = StepKit()
    square(StepKitAdapter(kit), side_cm=20)
    assert kit.log == ["drive 8 steps", "rotate L x1"] * 4


def test_classic_class_adapter_matches_the_object_adapter():
    robot, kit = StepKitRobot(), StepKit()
    square(robot)
    square(StepKitAdapter(kit))
    assert robot.log == kit.log
    assert isinstance(robot, StepKit)  # a class adapter is the adaptee too


def test_classic_native_robot_needs_no_adapter():
    t = TurtleBot()
    square(t, 10)
    assert t.log[:2] == ["forward 10 cm", "turn 90°"]


@pytest.mark.parametrize("degrees, expected", [(90, ("L", 1)), (-90, ("R", 1)), (180, ("L", 2)), (-270, ("R", 3))])
def test_classic_turns_translate_to_quarter_turns(degrees, expected):
    assert to_quarter_turns(degrees) == expected


def test_classic_adapter_refuses_what_the_kit_cant_do():
    kit = StepKit()
    with pytest.raises(ValueError, match="quarter turns"):
        StepKitAdapter(kit).turn(45)
    assert kit.log == []


# ---------------------------------------------------------------- the contract: every adapter is the same client

def every_client():
    """The three provider adapters plus the function adapter, each over a fresh fake."""
    chat, messages, gemini = providers()
    fn = FunctionClient(lambda prompt: ANSWERS.get(prompt.split("\n\n")[-1], "?"), name="local")
    return [chat, messages, gemini, fn]


@pytest.mark.parametrize("client", every_client(), ids=lambda c: getattr(c, "name", "client"))
def test_every_adapter_is_an_llm_client(client):
    assert isinstance(client, LLMClient)
    r = client.complete(Request(QUESTION))
    assert isinstance(r, Response)
    assert r.text == ANSWERS[QUESTION]
    assert r.input_tokens > 0 and r.output_tokens > 0


@pytest.mark.parametrize("client", every_client(), ids=lambda c: getattr(c, "name", "client"))
def test_every_adapter_raises_our_bad_request_for_an_empty_prompt(client):
    with pytest.raises(BadRequest):
        client.complete(Request("   "))


def test_the_three_providers_give_equal_responses_apart_from_model_and_provider():
    a, b, c = (p.complete(Q) for p in providers())
    assert a.text == b.text == c.text == f"[{SYSTEM}] {ANSWERS[QUESTION]}"
    assert (a.input_tokens, a.output_tokens) == (b.input_tokens, b.output_tokens) == (c.input_tokens, c.output_tokens)
    assert {a.provider, b.provider, c.provider} == {"chat-completions", "messages", "generate-content"}


def test_raw_is_kept_but_left_out_of_equality():
    a = providers()[0].complete(Q)
    assert isinstance(a, AdaptedResponse) and a.raw.choices[0].message.role == "assistant"
    b = AdaptedResponse(**{**a.__dict__, "raw": None})
    assert a == b
    assert "raw" not in repr(a)


# ---------------------------------------------------------------- 1. translating the request

def test_chat_completions_puts_the_system_prompt_first_as_a_message():
    chat = providers()[0]
    chat.complete(Q)
    call = chat.sdk.calls[-1]
    assert call["messages"] == [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}]
    assert call["max_completion_tokens"] == 256 and call["model"] == "gpt-fake-mini"


def test_messages_sends_system_separately_and_always_sends_max_tokens():
    messages = providers()[1]
    messages.complete(Q)
    call = messages.sdk.calls[-1]
    assert call["system"] == SYSTEM
    assert [m["role"] for m in call["messages"]] == ["user"]
    assert call["max_tokens"] == 256


def test_messages_leaves_system_out_when_there_isnt_one():
    messages = providers()[1]
    messages.complete(Request(QUESTION))
    assert messages.sdk.calls[-1]["system"] is None


def test_generate_content_puts_system_and_limits_in_the_config():
    gemini = providers()[2]
    gemini.complete(Q)
    call = gemini.sdk.calls[-1]
    assert call["config"] == {"temperature": 0.0, "max_output_tokens": 256, "system_instruction": SYSTEM}
    assert call["contents"] == [{"role": "user", "parts": [{"text": QUESTION}]}]


@pytest.mark.parametrize("adapter", providers(), ids=lambda a: a.name)
def test_model_aliases_map_and_unknown_names_pass_through(adapter):
    adapter.complete(Request(QUESTION, model="large"))
    adapter.complete(Request(QUESTION, model="some-specific-model"))
    sent = [c["model"] for c in adapter.sdk.calls]
    assert sent == [MODELS[adapter.name]["large"], "some-specific-model"]


def test_messages_refuses_a_temperature_it_cant_do_without_calling():
    messages = providers()[1]
    with pytest.raises(BadRequest, match="0 to 1"):
        messages.complete(Request(QUESTION, temperature=1.5))
    assert messages.sdk.calls == []


@pytest.mark.parametrize("adapter", [providers()[0], providers()[2]], ids=lambda a: a.name)
def test_the_others_pass_a_high_temperature_through(adapter):
    r = adapter.complete(Request(QUESTION, temperature=1.5))
    assert "temperature 1.5" in r.text


# ---------------------------------------------------------------- 2. translating the response

@pytest.mark.parametrize("adapter", providers(), ids=lambda a: a.name)
def test_a_cut_off_reply_says_length_on_every_provider(adapter):
    r = adapter.complete(Request(QUESTION, max_tokens=3))
    assert r.finish == "length"
    assert r.output_tokens == 3 and r.text == "It makes an"


@pytest.mark.parametrize("adapter", providers(), ids=lambda a: a.name)
def test_a_whole_reply_says_stop(adapter):
    assert adapter.complete(Q).finish == "stop"


def test_a_withheld_reply_raises_blocked_instead_of_returning_nothing():
    gemini = providers(blocked=[QUESTION])[2]
    with pytest.raises(Blocked, match="SAFETY"):
        gemini.complete(Request(QUESTION))


def test_blocked_is_a_bad_request_so_retrying_leaves_it_alone():
    gemini = providers(blocked=[QUESTION])[2]
    client = Retrying(gemini, sleep=no_sleep)
    with pytest.raises(Blocked):
        client.complete(Request(QUESTION))
    assert len(gemini.sdk.calls) == 1


# ---------------------------------------------------------------- 3. translating the errors

@pytest.mark.parametrize("name, expected, wait", [
    ("chat-completions", RateLimited, 1.0),
    ("messages", TransientError, None),
    ("generate-content", RateLimited, 2.0),
])
def test_each_bad_moment_becomes_our_error_with_its_wait(name, expected, wait):
    adapter = {a.name: a for a in providers(BAD_MOMENT)}[name]
    with pytest.raises(expected) as info:
        adapter.complete(Q)
    assert info.value.retry_after == wait
    assert info.value.__cause__ is BAD_MOMENT[name][0]  # the SDK's own error is kept, not swallowed


@pytest.mark.parametrize("error, expected", [
    (vendors.OpenAIBadRequestError("nope"), BadRequest),
    (vendors.OpenAIStyleError("bad key", 401), AuthError),
    (vendors.OpenAIStyleError("upstream", 502), TransientError),
    (vendors.OpenAIConnectionError("reset by peer"), TransientError),
])
def test_chat_completions_error_table(error, expected):
    adapter = ChatCompletionsAdapter(vendors.ChatCompletionsSDK(ANSWERS, [error]))
    with pytest.raises(expected):
        adapter.complete(Q)


@pytest.mark.parametrize("error, expected", [
    (vendors.anthropic_rate_limited("3"), RateLimited),
    (vendors.anthropic_bad_request("bad"), BadRequest),
    (vendors.AnthropicStyleError("denied", 403, "permission_error"), AuthError),
    (vendors.AnthropicStyleError("oops", 500, "api_error"), TransientError),
])
def test_messages_error_table(error, expected):
    adapter = MessagesAdapter(vendors.MessagesSDK(ANSWERS, [error]))
    with pytest.raises(expected):
        adapter.complete(Q)


@pytest.mark.parametrize("error, expected", [
    (vendors.unavailable(), TransientError),
    (vendors.invalid_argument("bad"), BadRequest),
    (vendors.GeminiStyleError(403, "PERMISSION_DENIED", "no"), AuthError),
    (vendors.resource_exhausted(retry_delay=None), RateLimited),
])
def test_generate_content_error_table(error, expected):
    adapter = GenerateContentAdapter(vendors.GenerateContentSDK(ANSWERS, [error]))
    with pytest.raises(expected):
        adapter.complete(Q)


VENDOR_ERRORS = (vendors.OpenAIStyleError, vendors.OpenAIConnectionError, vendors.AnthropicStyleError,
                 vendors.GeminiStyleError)


@pytest.mark.parametrize("adapter", [
    ChatCompletionsAdapter(vendors.ChatCompletionsSDK(ANSWERS, [vendors.OpenAIStyleError("teapot", 418)])),
    MessagesAdapter(vendors.MessagesSDK(ANSWERS, [vendors.AnthropicStyleError("odd", 499, "unknown_error")])),
    GenerateContentAdapter(vendors.GenerateContentSDK(ANSWERS, [vendors.GeminiStyleError(300, "WEIRD", "?")])),
], ids=lambda a: a.name)
def test_even_an_unexpected_status_comes_out_as_one_of_ours(adapter):
    with pytest.raises(LLMError) as info:
        adapter.complete(Q)
    assert not isinstance(info.value, VENDOR_ERRORS)
    assert isinstance(info.value.__cause__, VENDOR_ERRORS)


@pytest.mark.parametrize("value, expected", [("2", 2.0), ("2s", 2.0), ("1.5s", 1.5), (" 3 ", 3.0), ("soon", None), (None, None)])
def test_seconds_reads_both_kinds_of_wait(value, expected):
    assert seconds(value) == expected


@pytest.mark.parametrize("status, expected", [(None, TransientError), (408, TransientError), (429, RateLimited),
                                              (500, TransientError), (529, TransientError), (401, AuthError),
                                              (404, BadRequest), (302, LLMError)])
def test_classify(status, expected):
    assert type(classify(status, "x")) is expected


# ---------------------------------------------------------------- with part 3's decorators on top

@pytest.mark.parametrize("name", list(MODELS))
def test_retrying_from_part_3_retries_every_providers_bad_moment(name):
    clock = FakeTime()
    adapter = {a.name: a for a in providers(BAD_MOMENT)}[name]
    client = Retrying(adapter, sleep=clock.sleep, jitter=lambda: 1.0)
    r = client.complete(Q)
    assert r.text.endswith(ANSWERS[QUESTION])
    assert len(adapter.sdk.calls) == 2
    assert clock.sleeps == [{"chat-completions": 1.0, "messages": 0.5, "generate-content": 2.0}[name]]


@pytest.mark.parametrize("adapter", providers(), ids=lambda a: a.name)
def test_a_full_part_3_stack_works_on_every_adapter(adapter):
    tracer = Tracer()
    client = build(adapter, [("tracing", {"tracer": tracer}), "caching", ("retrying", {"sleep": no_sleep})])
    first, second = client.complete(Q), client.complete(Q)
    assert not first.cached and second.cached
    assert isinstance(second, AdaptedResponse) and second.provider == adapter.name  # caching kept the type
    assert len(adapter.sdk.calls) == 1
    assert find(client, Caching).hits == 1
    assert [s.status for s in tracer.spans] == ["ok", "ok"]


def test_the_demo_runs(capsys):
    main()
    out = capsys.readouterr().out
    assert "== 6." in out and "Traceback" not in out


# ---------------------------------------------------------------- the function adapters

def test_function_client_adapts_a_plain_function():
    seen = []
    client = FunctionClient(lambda p: seen.append(p) or "one two three four", name="local")
    r = client.complete(Request("hello", system="Be brief.", max_tokens=2))
    assert seen == ["Be brief.\n\nhello"]
    assert (r.text, r.model, r.output_tokens) == ("one two", "local", 2)


def test_as_function_goes_the_other_way():
    ask = as_function(providers()[1], model="small", system=SYSTEM)
    assert ask(QUESTION) == f"[{SYSTEM}] {ANSWERS[QUESTION]}"
    assert ask.__name__ == "ask_MessagesAdapter"


# ---------------------------------------------------------------- characterisation tests for before.py

def test_before_drops_the_system_prompt_for_one_provider():
    texts = {name: before.ask(name, sdk, QUESTION, system=SYSTEM)["text"] for name, sdk in (
        ("openai", vendors.ChatCompletionsSDK(ANSWERS)), ("anthropic", vendors.MessagesSDK(ANSWERS)),
        ("gemini", vendors.GenerateContentSDK(ANSWERS)))}
    assert texts["openai"] == texts["anthropic"] == f"[{SYSTEM}] {ANSWERS[QUESTION]}"
    assert texts["gemini"] == ANSWERS[QUESTION]  # the bug: no system_instruction in that branch


def test_before_only_recognises_the_first_providers_rate_limit():
    outcomes = {}
    for name, sdk in (("openai", vendors.ChatCompletionsSDK(ANSWERS, BAD_MOMENT["chat-completions"])),
                      ("anthropic", vendors.MessagesSDK(ANSWERS, BAD_MOMENT["messages"])),
                      ("gemini", vendors.GenerateContentSDK(ANSWERS, BAD_MOMENT["generate-content"]))):
        with pytest.raises(LLMError) as info:
            before.ask(name, sdk, QUESTION)
        outcomes[name] = (type(info.value), info.value.retry_after if isinstance(info.value, TransientError) else None)
    # the bug: a 529 and Gemini's 429 come out as plain LLMError, which no retry layer will retry,
    # and even the one 429 it does recognise loses the provider's Retry-After
    assert outcomes == {"openai": (RateLimited, None), "anthropic": (LLMError, None), "gemini": (LLMError, None)}


def test_the_adapters_fix_both():
    gemini = providers()[2]
    assert gemini.complete(Q).text.startswith(f"[{SYSTEM}]")
    for adapter in providers(BAD_MOMENT):
        with pytest.raises(TransientError):
            adapter.complete(Q)
