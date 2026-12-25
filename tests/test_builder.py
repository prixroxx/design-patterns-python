"""Tests for part 12: Builder. Run with `python -m pytest -q`."""
import dataclasses
import json

import pytest

from builder import before
from builder.builder import InvalidRequest, RequestBuilder
from builder.classic import AssemblyCard, PrintPlate, ToyBuilder, camel, elephant, make
from builder.demo import EMAIL, EXAMPLES, QUESTION, SOURCES, agent_turn, impossible, retrieval_prompt, run
from builder.presets import LOOKUP_ORDER, ORDER_ISSUE, START_RETURN, extract_json, summarise, support_agent
from builder.prompt import PromptBuilder, PromptTooLong
from builder.provider import (
    MODELS,
    BadRequest,
    Client,
    FakeClock,
    GaveUp,
    Provider,
    Timeout,
    check,
    estimate_tokens,
    payload_tokens,
)
from builder.pythonic import BASE, EXTRACT, Settings
from builder.request import Message, ToolChoice, freeze, thaw


def minimal(model="small"):
    return RequestBuilder(model).user("Hello").max_tokens(100)


def client():
    return Client(Provider(FakeClock()))


# ---------------------------------------------------------------- the classic version

def test_the_elephant_plate_adds_up_every_part():
    plate = make(elephant, PrintPlate())
    assert plate.parts == ("axle block + 4 wheels", "body (orange)", "4 legs", "head with trunk", "2 ears",
                           "saddle cloth (mirror-work)")
    assert (plate.grams, plate.minutes) == (70, 269)
    assert str(plate).startswith("6 parts, 70 g, 4 h 29 min")


def test_the_same_director_makes_an_assembly_card():
    card = make(elephant, AssemblyCard())
    assert len(card) == 6
    assert card[0] == "1. Push the 4 wheels onto the axles. They should spin."
    assert card[-1] == "6. Lay the mirror-work saddle over the join. Done!"


def test_a_second_director_uses_the_same_builders_differently():
    plate = make(camel, PrintPlate())
    assert "2 ears" not in plate.parts and "head" in plate.parts
    assert [s.split(". ", 1)[0] for s in make(camel, AssemblyCard())] == ["1", "2", "3", "4", "5"]


def test_the_director_owns_the_order():
    """Wheels before body, head before ears: the order lives in elephant(), not in the builders."""
    card = make(elephant, AssemblyCard())
    assert "wheels" in card[0] and "body" in card[1]
    assert next(i for i, c in enumerate(card) if "head" in c) < next(i for i, c in enumerate(card) if "ears" in c)


@pytest.mark.parametrize("builder", [PrintPlate, AssemblyCard])
def test_both_builders_have_every_step_of_the_interface(builder):
    steps = [n for n in ToyBuilder.__dict__ if not n.startswith("_")]
    assert steps == ["base", "body", "legs", "head", "ears", "saddle"]
    assert all(callable(getattr(builder(), s)) for s in steps)


def test_each_builder_starts_empty():
    a, b = PrintPlate(), PrintPlate()
    elephant(a)
    assert b.parts == [] and b.grams == 0


# ---------------------------------------------------------------- the product

def test_a_built_request_is_frozen():
    req = minimal().build()
    with pytest.raises(dataclasses.FrozenInstanceError):
        req.max_tokens = 5000


def test_a_built_request_is_frozen_all_the_way_down():
    req = minimal().tool(LOOKUP_ORDER).tag(user_id="u1").build()
    assert isinstance(req.messages, tuple) and isinstance(req.tools, tuple)
    with pytest.raises(TypeError):
        req.metadata["user_id"] = "someone else"
    with pytest.raises(TypeError):
        req.tools[0].parameters["properties"]["order_id"] = {}
    with pytest.raises(AttributeError):
        req.messages.append(Message("user", "and another thing"))


def test_freeze_and_thaw_round_trip():
    value = {"a": [1, {"b": [2, 3]}], "c": "d"}
    frozen = freeze(value)
    assert isinstance(frozen["a"], tuple) and thaw(frozen) == value


def test_the_payload_is_a_fresh_copy_every_time():
    req = minimal().tag(user_id="u1").build()
    p = req.to_payload()
    p["metadata"]["user_id"] = "changed"
    p["messages"].append({"role": "user", "content": "extra"})
    assert req.to_payload()["metadata"] == {"user_id": "u1"} and len(req.to_payload()["messages"]) == 1


@pytest.mark.parametrize("choice, wire", [
    (ToolChoice("auto"), {"type": "auto"}),
    (ToolChoice("none"), {"type": "none"}),
    (ToolChoice("any"), {"type": "any"}),
    (ToolChoice("tool", "lookup_order"), {"type": "tool", "name": "lookup_order"}),
])
def test_every_tool_choice_reaches_the_payload(choice, wire):
    """The fix for bug 3: to_payload() writes whatever choice is set; nothing is dropped for looking unusual."""
    b = minimal().tool(LOOKUP_ORDER)
    b._choice = choice
    assert b.build().to_payload()["tool_choice"] == wire


def test_unset_fields_stay_out_of_the_payload_and_client_settings_never_go_in():
    p = minimal().timeout(12).retries(1).build().to_payload()
    assert set(p) == {"model", "max_tokens", "messages"}


def test_json_output_sends_format_and_schema_together():
    p = minimal().json_output(ORDER_ISSUE, name="order_issue").build().to_payload()
    assert p["response_format"] == {"type": "json_schema", "name": "order_issue", "schema": ORDER_ISSUE}


def test_summary_names_what_matters():
    req = support_agent().user("hi").force_tool("lookup_order").build()
    assert req.summary() == "small | 1 msg | max 400 | t=0.2 | tools=lookup_order,start_return | choice=lookup_order | timeout 20s x3"
    assert json.loads(str(req))["model"] == "small"


# ---------------------------------------------------------------- steps check their own argument

@pytest.mark.parametrize("step, arg, message", [
    ("temperature", 5, "temperature: 5 is outside 0 to 2"),
    ("temperature", -0.1, "outside 0 to 2"),
    ("max_tokens", 0, "at least 1"),
    ("max_tokens", 1.5, "whole number"),
    ("max_tokens", True, "whole number"),
    ("top_p", 0, "outside 0 to 1"),
    ("top_p", 1.5, "outside 0 to 1"),
    ("timeout", 0, "outside 0 to 600s"),
    ("timeout", 1000, "outside 0 to 600s"),
    ("retries", -1, "outside 0 to 10"),
    ("retries", 2.0, "outside 0 to 10"),
])
def test_a_step_refuses_a_bad_argument_on_its_own_line(step, arg, message):
    with pytest.raises(ValueError, match=message):
        getattr(RequestBuilder("small"), step)(arg)


def test_retries_that_look_like_a_timeout_get_a_hint():
    """The fix for bug 2: named steps can't be swapped, and the likeliest slip says what it probably was."""
    with pytest.raises(ValueError, match=r"did you mean timeout\(30\)"):
        RequestBuilder("small").retries(30)


def test_stop_is_capped_at_four():
    b = RequestBuilder("small").stop("a", "b", "c")
    b.stop("d")
    with pytest.raises(ValueError, match="at most 4"):
        b.stop("e")


def test_a_tool_cannot_be_added_twice():
    with pytest.raises(ValueError, match="added twice"):
        RequestBuilder("small").tool(LOOKUP_ORDER).tool(LOOKUP_ORDER)


@pytest.mark.parametrize("step", ["user", "assistant", "system"])
def test_empty_text_is_refused(step):
    with pytest.raises(ValueError, match="empty"):
        getattr(RequestBuilder("small"), step)("   ")


def test_json_output_needs_an_object_schema():
    with pytest.raises(ValueError, match="object with properties"):
        RequestBuilder("small").json_output({"type": "string"}, name="x")


def test_every_step_returns_the_same_builder_so_steps_chain():
    b = RequestBuilder()
    steps = [b.model("small"), b.system("s"), b.user("u"), b.assistant("a"), b.tool_result("t", "r"),
             b.max_tokens(10), b.temperature(0), b.stop("x"), b.tool(LOOKUP_ORDER), b.force_tool("lookup_order"),
             b.tag(k="v"), b.timeout(5), b.retries(1)]
    assert all(s is b for s in steps)


# ---------------------------------------------------------------- build() checks the combinations

def test_a_minimal_request_builds():
    req = minimal().build()
    assert req.model == "small" and req.messages == (Message("user", "Hello"),) and req.max_tokens == 100
    assert check(req.to_payload()) == []


def test_build_reports_every_problem_at_once():
    with pytest.raises(InvalidRequest) as e:
        impossible().build()
    assert e.value.problems == [
        "max_tokens: 1500 is more than tiny allows (1024)",
        "tools: tiny can't call tools",
        "tool_choice: force_tool('gift_wrapping') but the tools are gift_wrap",
        "json_output: tiny can't follow a JSON schema",
        "json_output and a forced tool: one reply can't be both a tool call and the JSON",
    ]
    assert str(e.value).startswith("5 problems with this request:\n  - max_tokens")


def test_the_provider_would_only_have_named_the_first():
    payload = impossible()._draft().to_payload()
    provider = Provider(FakeClock())
    with pytest.raises(BadRequest, match="max_tokens: 1500"):
        provider.send(payload, timeout=30)
    assert len(check(payload)) >= 3


@pytest.mark.parametrize("make_builder, problem", [
    (lambda: RequestBuilder().user("hi").max_tokens(10), "model: not set"),
    (lambda: RequestBuilder("gpt-imaginary").user("hi").max_tokens(10), "unknown model 'gpt-imaginary'"),
    (lambda: RequestBuilder("small").max_tokens(10), "messages: no user message"),
    (lambda: RequestBuilder("small").assistant("hello").user("hi").max_tokens(10), "first message must be from the user"),
    (lambda: RequestBuilder("small").user("hi"), "max_tokens: not set"),
    (lambda: minimal().max_tokens(4000), "max_tokens: 4000 is more than small allows (2048)"),
    (lambda: minimal("tiny").tool(LOOKUP_ORDER), "tools: tiny can't call tools"),
    (lambda: minimal().require_tool(), "require_tool() but no tools were added"),
    (lambda: minimal().force_tool("lookup_order"), "force_tool('lookup_order') but no tools were added"),
    (lambda: minimal().tool(START_RETURN).force_tool("lookup_order"), "the tools are start_return"),
    (lambda: minimal("tiny").json_output(ORDER_ISSUE, name="x"), "tiny can't follow a JSON schema"),
    (lambda: minimal().tool(LOOKUP_ORDER).require_tool().json_output(ORDER_ISSUE, name="x"), "can't be both"),
    (lambda: minimal().temperature(0.2).top_p(0.9), "set one, not both"),
    (lambda: RequestBuilder("tiny").user("word " * 3000).max_tokens(1000), "is more than tiny's 4000"),
])
def test_build_refuses_each_impossible_combination(make_builder, problem):
    b = make_builder()
    with pytest.raises(InvalidRequest) as e:
        b.build()
    assert any(problem in p for p in e.value.problems), e.value.problems
    assert b.problems() == e.value.problems


def test_the_order_of_steps_does_not_matter_for_checking():
    """force_tool() can come before tool(), and the model can come last: build() sees the whole request."""
    a = RequestBuilder().force_tool("lookup_order").user("hi").max_tokens(50).tool(LOOKUP_ORDER).model("small").build()
    b = RequestBuilder("small").user("hi").tool(LOOKUP_ORDER).force_tool("lookup_order").max_tokens(50).build()
    assert a == b


def test_message_order_is_kept():
    req = RequestBuilder("small").user("1").assistant("2").user("3").max_tokens(5).build()
    assert [m.content for m in req.messages] == ["1", "2", "3"]


BROKEN = [
    lambda: minimal().max_tokens(4000),
    lambda: minimal("tiny").tool(LOOKUP_ORDER),
    lambda: minimal().force_tool("lookup_order"),
    lambda: minimal().tool(START_RETURN).force_tool("lookup_order"),
    lambda: minimal("tiny").json_output(ORDER_ISSUE, name="x"),
    lambda: RequestBuilder("tiny").user("word " * 3000).max_tokens(1000),
    lambda: RequestBuilder("small").assistant("hello").user("hi").max_tokens(10),
    lambda: impossible(),
]


@pytest.mark.parametrize("make_builder", BROKEN)
def test_anything_the_provider_would_refuse_build_refuses_first(make_builder):
    b = make_builder()
    assert check(b._draft().to_payload()), "the provider would accept this, so it isn't a useful case"
    assert b.problems()


@pytest.mark.parametrize("make_builder", [
    lambda: minimal(),
    lambda: support_agent().user("hi"),
    lambda: support_agent().user("hi").force_tool("lookup_order"),
    lambda: extract_json(ORDER_ISSUE, name="order_issue").user(EMAIL),
    lambda: summarise().user("a long day"),
])
def test_anything_build_accepts_the_provider_accepts(make_builder):
    assert check(make_builder().build().to_payload()) == []


# ---------------------------------------------------------------- building twice, copies and variations

def test_building_twice_gives_equal_independent_requests():
    b = minimal().tag(user_id="u1")
    first, second = b.build(), b.build()
    assert first == second and first is not second


def test_steps_after_build_do_not_change_what_was_built():
    b = minimal()
    req = b.build()
    b.user("one more thing").tag(user_id="u2").stop("###")
    assert len(req.messages) == 1 and dict(req.metadata) == {} and req.stop == ()


def test_a_copy_is_independent():
    base = support_agent().user("hi")
    a = base.copy().force_tool("lookup_order").tag(user_id="u_a")
    b = base.copy().no_tools()
    ra, rb = a.build(), b.build()
    assert ra.tool_choice == ToolChoice("tool", "lookup_order") and rb.tool_choice == ToolChoice("none")
    assert dict(rb.metadata) == {} and base.build().tool_choice is None


def test_from_request_makes_a_checked_variation():
    req = support_agent().user("hi").build()
    same = RequestBuilder.from_request(req).build()
    assert same == req
    with pytest.raises(InvalidRequest, match="tiny can't call tools"):
        RequestBuilder.from_request(req).model("tiny").build()


def test_dataclasses_replace_on_the_product_is_not_checked():
    """A trap: replace() makes a new ChatRequest without the builder, so nothing checks it. The
    provider finds out. Use RequestBuilder.from_request() for variations of a built request."""
    req = minimal().build()
    bad = dataclasses.replace(req, max_tokens=4000)
    with pytest.raises(BadRequest, match="max_tokens: 4000"):
        client().send(bad)


def test_a_shared_builder_leaks_between_requests():
    """The other trap: one module-level builder, built from twice. The second customer's request
    carries the first one's question. Presets return a new builder per call for this reason."""
    shared = support_agent()
    first = shared.user("Where is order #1111?").build()
    second = shared.user("Where is order #2222?").build()
    assert [m.content for m in second.messages] == ["Where is order #1111?", "Where is order #2222?"]
    assert support_agent() is not support_agent()
    assert len(first.messages) == 1


def test_tags_are_never_shared_between_builders():
    """The fix for bug 1: every builder starts with its own empty metadata."""
    support_agent(user_id="u_asha").user("hi").build()
    assert dict(summarise().user("x").build().metadata) == {"job": "nightly-summary"}
    assert dict(minimal().build().metadata) == {}


def test_tags_merge():
    req = minimal().tag(user_id="u1").tag(job="j").tag(user_id="u2").build()
    assert dict(req.metadata) == {"user_id": "u2", "job": "j"}


def test_describe_lists_what_is_set():
    rows = dict(support_agent(user_id="u").user("hi").force_tool("lookup_order").describe())
    assert rows["tools"] == "lookup_order, start_return" and rows["tool_choice"] == "lookup_order"
    assert rows["metadata"] == "user_id" and rows["retries"] == "2" and "json_output" not in rows


# ---------------------------------------------------------------- presets (the director's job)

def test_presets_hand_out_a_new_builder_every_call():
    assert support_agent() is not support_agent()
    assert extract_json(ORDER_ISSUE, name="a") is not extract_json(ORDER_ISSUE, name="a")


def test_support_agent_tags_the_user_only_when_given():
    assert dict(support_agent().user("hi").build().metadata) == {}
    assert dict(support_agent(user_id="u9").user("hi").build().metadata) == {"user_id": "u9"}


def test_a_forced_tool_is_called():
    reply = client().send(support_agent().user(QUESTION).force_tool("lookup_order").build())
    assert reply.kind == "tool_call" and reply.tool == "lookup_order" and reply.args() == {"order_id": "48213"}


def test_the_agent_turn_looks_up_then_answers():
    first, reply, second, answer = agent_turn(client())
    assert reply.kind == "tool_call"
    assert [m.role for m in second.messages] == ["user", "assistant", "tool"]
    assert second.tool_choice == ToolChoice("none") and first.tool_choice == ToolChoice("tool", "lookup_order")
    assert "27 December" in answer.text


def test_extract_json_gets_every_field():
    c = client()
    reply = c.send(extract_json(ORDER_ISSUE, name="order_issue").user(EMAIL).build())
    assert reply.json() == {"order_id": "48213", "problem": "cracked", "wants": "replacement", "email": "asha@example.com"}
    assert c.provider.clock.now() == 5.0


def test_a_preset_can_be_changed_after():
    req = extract_json(ORDER_ISSUE, name="x").user("hi").max_tokens(150).model("large").build()
    assert (req.max_tokens, req.model, req.temperature) == (150, "large", 0.0)


@pytest.mark.parametrize("words, cap", [(120, 200), (40, 80), (1000, 1520)])
def test_summarise_caps_output_from_the_word_count(words, cap):
    assert summarise(words=words).user("x").build().max_tokens == cap


def test_a_preset_on_the_wrong_model_is_caught_at_build():
    with pytest.raises(InvalidRequest, match="tiny can't follow a JSON schema"):
        extract_json(ORDER_ISSUE, name="x", model="tiny").user(EMAIL).build()


# ---------------------------------------------------------------- the prompt builder

def prompt(budget=None, **kw):
    b = PromptBuilder(**kw).role("You help.").rule("Cite sources.").question("When?")
    for ref, text, score in SOURCES:
        b.source(ref, text, score)
    for q, a in EXAMPLES:
        b.example(q, a)
    if budget:
        b.budget(budget)
    return b.build()


def test_role_and_question_are_required():
    with pytest.raises(ValueError, match="role and question not set"):
        PromptBuilder().build()


def test_sections_go_in_a_fixed_order_whatever_order_they_were_added():
    a = PromptBuilder().question("Q?").source("r", "fact", 1).example("eq", "ea").rule("R").role("Role").build()
    assert a.system == "Role\n\nRules:\n- R"
    assert [m.role for m in a.messages] == ["user", "assistant", "user"]
    assert a.messages[-1].content == "Sources:\n[1] (r) fact\n\nQuestion: Q?"


def test_no_budget_means_nothing_is_dropped():
    p = prompt()
    assert p.dropped == () and len(p.sources) == 4 and p.examples == 3


def test_the_demo_prompt_is_trimmed_in_the_documented_order():
    p = retrieval_prompt()
    assert [n for _, n in p.log] == [265, 232, 207, 186, 186]
    assert p.dropped == ("example 'Can I change the colour after ordering?'", "example 'Do you deliver to Pune?'",
                         "source returns#3 (score 0.18)")
    assert p.tokens <= p.budget and p.examples == 1


def test_trimming_keeps_the_minimum_sources_then_drops_the_last_example():
    p = prompt(budget=60, keep_sources=1)
    assert len(p.sources) == 1 and p.sources[0].ref == "shipping#1" and p.examples == 0
    assert p.dropped[-1].startswith("example 'Has my order shipped?'")


def test_too_small_a_budget_says_so():
    with pytest.raises(PromptTooLong, match="the budget is 40"):
        prompt(budget=40)


def test_sources_are_numbered_after_trimming_and_in_score_order():
    """Number after trimming, or [3] in the reply could point to a source the model never saw."""
    p = prompt(budget=125)
    body = p.messages[-1].content
    assert "[1] (shipping#1)" in body and "[3] (holidays#1)" in body and "[4]" not in body


def test_the_prompt_counts_tokens_the_way_the_provider_does():
    p = retrieval_prompt()
    req = RequestBuilder("small").prompt(p).max_tokens(200).build()
    assert payload_tokens(req.to_payload()) == p.tokens


def test_a_prompt_drops_into_a_request():
    p = retrieval_prompt()
    req = support_agent().prompt(p).build()
    assert req.system.endswith(p.system) and req.messages == p.messages


@pytest.mark.parametrize("budget", [46, 70, 100, 125, 150, 300])
def test_a_budgeted_prompt_always_fits_and_keeps_its_required_parts(budget):
    p = prompt(budget=budget)
    assert p.tokens <= budget
    assert p.system.startswith("You help.") and p.messages[-1].content.endswith("Question: When?")
    assert len(p.sources) >= 1


def test_the_log_says_why_the_prompt_is_this_size():
    p = retrieval_prompt()
    assert p.log[0][0] == "all sections: 4 sources, 3 examples" and p.log[-1][0] == "fits: 186 of 190"


# ---------------------------------------------------------------- the provider and the client

def test_estimate_tokens_is_four_characters_a_token():
    assert [estimate_tokens(s) for s in ("", "a", "abcd", "abcde")] == [0, 1, 1, 2]


def test_the_client_retries_timeouts_then_gives_up():
    provider = Provider(FakeClock())
    req = minimal().max_tokens(400).timeout(2).retries(2).build()  # the reply takes 5 s
    with pytest.raises(GaveUp) as e:
        Client(provider).send(req)
    assert e.value.attempts == 3 and len(provider.received) == 3
    assert e.value.seconds == pytest.approx(3 * 2 + 0.25 + 0.5)


def test_a_bad_request_is_never_retried():
    provider = Provider(FakeClock())
    bad = dataclasses.replace(minimal().retries(5).build(), max_tokens=9999)
    with pytest.raises(BadRequest):
        Client(provider).send(bad)
    assert len(provider.received) == 1 and len(provider.refused) == 1


def test_a_slow_reply_times_out():
    with pytest.raises(Timeout):
        Provider(FakeClock()).send(minimal().max_tokens(400).build().to_payload(), timeout=1)


def test_the_scripted_model_guesses_when_left_to_choose():
    reply = client().send(support_agent().user(QUESTION).build())
    assert reply.kind == "text" and "two to three days" in reply.text


def test_the_models_table_is_what_both_sides_use():
    assert MODELS["small"].max_output == 2048 and not MODELS["tiny"].tools and MODELS["large"].context == 32_000


# ---------------------------------------------------------------- the Python way, without a builder

def test_keyword_only_settings_cannot_be_passed_by_position():
    with pytest.raises(TypeError):
        Settings("small", 400)  # noqa


def test_replace_re_runs_the_checks():
    with pytest.raises(ValueError, match="max_tokens: 4000"):
        dataclasses.replace(BASE, max_tokens=4000)
    assert (EXTRACT.temperature, EXTRACT.timeout, EXTRACT.retries, EXTRACT.model) == (0.0, 30, 3, "small")


def test_settings_check_their_rules_and_stay_frozen():
    with pytest.raises(ValueError, match="forced_tool"):
        Settings(model="small", max_tokens=10, forced_tool="lookup_order")
    s = Settings(model="small", max_tokens=10, stop=["###"])
    assert s.stop == ("###",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.retries = 30


# ---------------------------------------------------------------- the demo

def test_the_demo_runs_end_to_end(capsys):
    run()
    out = capsys.readouterr().out
    assert "reply: tool_call lookup_order({'order_id': '48213'})" in out
    assert "5 problems with this request:" in out and "provider saw: 4 requests so far, refused 0" in out
    assert "186 tokens  fits: 186 of 190" in out
    assert "gave up after 31 attempts and 200.75s" in out


# ---------------------------------------------------------------- before.py: characterisation tests

def test_before_bug1_a_shared_default_tags_the_nightly_summary_with_a_customer():
    """Bug 1. metadata={} is one dict, made once, shared by every request that doesn't pass its own.
    support_agent() writes the customer's id into it; the nightly summary is then logged as theirs."""
    before.support_agent(QUESTION, "u_asha")
    nightly = before.summarise("a quiet day")
    assert nightly.metadata == {"user_id": "u_asha"}
    assert before.ChatRequest("small", []).stop is before.ChatRequest("large", []).stop  # same trap, not yet sprung


def test_before_bug2_timeout_and_retries_are_swapped_by_position():
    """Bug 2. Fourteen positional arguments, and the last two are both numbers. The extractor
    meant retries=3, timeout=30; it got a 3-second timeout and 30 retries."""
    req = before.extract_order(EMAIL)
    assert (req.timeout, req.retries) == (3, 30)
    provider = Provider(FakeClock())
    with pytest.raises(GaveUp) as e:
        before.send(provider, req)
    assert e.value.attempts == 31 and e.value.seconds == pytest.approx(200.75)
    assert Provider.latency(req.to_payload()) == 5.0


def test_before_bug3_a_named_tool_choice_is_dropped():
    """Bug 3. to_payload() knows the three word choices; a tool's name isn't one of them, so it's
    left out, the model is free to choose, and it guesses the delivery date."""
    req = before.support_agent(QUESTION, "u1")
    payload = req.to_payload()
    assert req.tool_choice == "lookup_order" and "tool_choice" not in payload and payload["tools"]
    reply = before.send(Provider(FakeClock()), req)
    assert reply.kind == "text" and reply.text == "It should be with you in two to three days."


def test_before_bug4_an_impossible_request_is_only_found_by_the_provider():
    """Bug 4. The constructor accepts anything. The summary asks the small model for 4000 tokens,
    and the first thing to notice is the provider, at send time, in the nightly job."""
    req = before.summarise("a quiet day")
    assert req.max_tokens == 4000
    with pytest.raises(BadRequest, match="400: max_tokens: 4000 is more than small allows"):
        before.send(Provider(FakeClock()), req)


def test_the_refactor_fixes_all_four():
    c = client()
    support_agent(user_id="u_asha").user(QUESTION).build()
    assert dict(summarise().user("a quiet day").build().metadata) == {"job": "nightly-summary"}  # 1
    ex = extract_json(ORDER_ISSUE, name="order_issue").user(EMAIL).build()
    assert (ex.timeout, ex.retries) == (30, 3) and c.send(ex).json()["order_id"] == "48213"  # 2
    agent = support_agent().user(QUESTION).force_tool("lookup_order").build()
    assert agent.to_payload()["tool_choice"] == {"type": "tool", "name": "lookup_order"}  # 3
    with pytest.raises(InvalidRequest, match="4000 is more than small"):  # 4, at build time
        RequestBuilder("small").user("a quiet day").max_tokens(4000).build()
