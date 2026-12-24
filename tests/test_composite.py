"""Tests for part 10: Composite. Run with `python -m pytest -q`."""
import pytest

from composite import before, tree
from composite.agents import Agent, Call, Final, Parallel, ScriptedPlanner, prompt_tokens
from composite.classic import Assembly, Part, shadow_puzzle_kit, summary
from composite.demo import compare, run, stops
from composite.lesson import CLAIM, TASK, make_before_team, make_team
from composite.parts import (
    Budget, BudgetExceeded, Component, Context, CycleError, Result, Spec, TooDeep, TooManySteps, Usage, run_tree,
)
from composite.tools import Tool, tool


def every_node():
    """One of each kind, built fresh: what the contract below is run against."""
    return [
        Tool(lambda task: f"did {task}", name="leaf"),
        Agent("agent", "an agent", ScriptedPlanner([Call("leaf", {"task": "{task}"}), Final("{leaf}")]),
              [Tool(lambda task: f"did {task}", name="leaf")]),
        Parallel("parallel", "a panel", [Tool(lambda task: "a", name="a"), Tool(lambda task: "b", name="b")]),
        make_team(),
    ]


# ---------------------------------------------------------------- the classic GoF version

def test_classic_assembly_adds_up_its_children():
    kit = shadow_puzzle_kit()
    assert kit.parts() == 6
    assert kit.grams() == 134
    assert kit.minutes() == 446


def test_classic_client_asks_a_part_and_a_kit_the_same_questions():
    kit = shadow_puzzle_kit()
    star = kit.children[1].children[0]
    assert summary(star) == "star: 1 part(s), 9 g, 0 h 38 min"
    assert summary(kit) == "shadow puzzle kit: 6 part(s), 134 g, 7 h 26 min"


def test_classic_assemblies_nest_to_any_depth():
    deep = Part("bead", 1, 2)
    for i in range(5):
        deep = Assembly(f"box {i}", deep, Part(f"lid {i}", 1, 1))
    assert deep.parts() == 6 and deep.grams() == 6 and deep.minutes() == 7


def test_classic_empty_assembly_is_zero_not_an_error():
    assert Assembly("nothing yet").grams() == 0 and Assembly("nothing yet").parts() == 0


def test_classic_bill_is_indented_by_depth():
    bill = shadow_puzzle_kit().bill()
    assert bill[0].startswith("shadow puzzle kit")
    assert "    star: 9 g, 38 min" in bill


# ---------------------------------------------------------------- the contract every node keeps

@pytest.mark.parametrize("node", every_node(), ids=lambda n: n.name)
def test_contract_spec_names_the_node(node):
    spec = node.spec()
    assert isinstance(spec, Spec) and spec.name == node.name and spec.params


@pytest.mark.parametrize("node", every_node(), ids=lambda n: n.name)
def test_contract_invoke_returns_a_result_with_its_subtree_usage(node):
    arg = node.spec().params[0]
    value = TASK if node.name == "lesson_planner" else "x"
    result, ledger = run_tree(node, {arg: value})
    assert isinstance(result, Result) and result.output
    assert result.usage == ledger.spent  # the root's usage is the whole bill, counted once


@pytest.mark.parametrize("node", every_node(), ids=lambda n: n.name)
def test_contract_walk_starts_with_the_node_itself(node):
    first = next(node.walk())
    assert first == (0, node)


@pytest.mark.parametrize("node", every_node(), ids=lambda n: n.name)
def test_contract_trace_enters_and_exits_in_pairs(node):
    arg = node.spec().params[0]
    _, ledger = run_tree(node, {arg: TASK})
    whats = [e.what for e in ledger.events]
    assert whats.count("enter") == whats.count("exit")
    assert ledger.events[0].what == "enter" and ledger.events[-1].what == "exit"
    assert ledger.events[0].path == ledger.events[-1].path == (node.name,)


def test_contract_a_parent_sees_an_agent_exactly_as_it_sees_a_tool():
    team = make_team()
    run_tree(team, {"task": TASK})
    shown = team.planner.seen[0]
    assert [s.name for s in shown] == ["calendar", "researcher", "maker", "write_plan"]
    assert all(type(s) is Spec for s in shown)
    assert dict((s.name, s.params) for s in shown)["researcher"] == ("task",)


# ---------------------------------------------------------------- the leaf

def test_tool_spec_comes_from_the_function():
    @tool(usd=0.002)
    def look_up(word: str, language: str = "en") -> str:
        """Look a word up in the dictionary.

        A second line nobody reads."""
        return word

    assert look_up.spec() == Spec("look_up", "Look a word up in the dictionary.", ("word", "language"))
    assert look_up.usd == 0.002


def test_tool_charges_one_tool_call_and_its_price():
    t = Tool(lambda q: q.upper(), name="shout", usd=0.003)
    result, ledger = run_tree(t, {"q": "hi"})
    assert result == Result("HI", Usage(tool_calls=1, usd=0.003))
    assert ledger.spent == result.usage


def test_tool_answers_an_unknown_argument_with_an_error_not_a_crash():
    t = Tool(lambda q: q, name="echo")
    result, ledger = run_tree(t, {"query": "hi"})
    assert result.output == "error: echo has no argument 'query'"
    assert ledger.spent == Usage()


def test_tool_has_no_children_and_no_add():
    t = Tool(lambda q: q, name="echo")
    assert t.children() == ()
    assert not hasattr(t, "add")  # the safe design: only composites can have children added


# ---------------------------------------------------------------- composites

def test_agent_calls_children_by_name_and_quotes_their_answers():
    a = Agent("a", "x", ScriptedPlanner([Call("up", {"s": "{task}"}), Call("rev", {"s": "{last}"}), Final("{up} then {rev}")]),
              [Tool(lambda s: s.upper(), name="up"),
               Tool(lambda s: s[::-1], name="rev")])
    result, _ = run_tree(a, {"task": "abc"})
    assert result.output == "ABC then CBA"


def test_agent_usage_is_its_own_model_calls_plus_its_childrens_usage():
    result, ledger = run_tree(make_team(), {"task": TASK})
    roll = tree.rollup(ledger.events)
    own = result.usage.usd - sum(roll[f"lesson_planner/{c}"].usd for c in ("calendar", "researcher", "maker", "write_plan"))
    assert result.usage.model_calls == 12 and result.usage.tool_calls == 8
    assert own == pytest.approx(0.0057, abs=1e-4)  # the root's five model turns, on the bigger model


def test_agent_tells_its_model_about_a_missing_tool_and_carries_on():
    a = Agent("a", "x", ScriptedPlanner([Call("ghost", {}), Final("{last}")]), [])
    a.planner.decide = _lenient(a.planner)
    result, _ = run_tree(a, {"task": "t"})
    assert result.output == "error: there is no tool called 'ghost'"


def _lenient(planner):
    """A planner that calls whatever its script says, even tools it was never shown (like a confused model)."""
    def decide(task, specs, history):
        move = planner.script[min(len(history), len(planner.script) - 1)]
        if isinstance(move, Final):
            return Final(move.text.replace("{last}", history[-1][1] if history else ""))
        return move
    return decide


def test_agent_without_a_final_answer_stops_after_max_steps():
    loop = Agent("loop", "x", ScriptedPlanner([Call("t", {})]), [Tool(lambda: "again", name="t")])
    with pytest.raises(TooManySteps) as err:
        run_tree(loop, {"task": "go"}, Budget(max_steps=3))
    assert err.value.path == ("loop",)


def test_scripted_planner_refuses_a_tool_it_was_not_shown():
    with pytest.raises(ValueError, match="only offered"):
        run_tree(Agent("a", "x", ScriptedPlanner([Call("secret", {})]), [Tool(lambda: 1, name="t")]), {"task": "t"})


def test_parallel_gives_every_child_the_same_arguments_and_joins():
    seen = []
    p = Parallel("p", "x", [Tool(lambda claim: seen.append(("a", claim)) or "yes", name="a"),
                            Tool(lambda claim: seen.append(("b", claim)) or "no", name="b")],
                 params=("claim",), join=lambda answers: ",".join(f"{k}={v}" for k, v in answers.items()))
    result, _ = run_tree(p, {"claim": "c"})
    assert seen == [("a", "c"), ("b", "c")]
    assert result.output == "a=yes,b=no"
    assert result.usage.tool_calls == 2


def test_fact_checker_disputes_a_claim_one_source_cannot_confirm():
    checker = tree.find(make_team(), "researcher/fact_checker")
    assert run_tree(checker, {"claim": CLAIM})[0].output == "confirmed by 2 of 2 sources"
    assert run_tree(checker, {"claim": "The Moon is made of cheese"})[0].output == "disputed: leave it out"


def test_a_subtree_runs_on_its_own_just_like_the_whole_tree():
    researcher = tree.find(make_team(), "researcher")
    result, ledger = run_tree(researcher, {"task": "solar system facts"})
    assert "99.8%" in result.output and "confirmed" in result.output
    assert ledger.events[0].path == ("researcher",)


def test_composite_refuses_two_children_with_the_same_name():
    a = Agent("a", "x", ScriptedPlanner([Final("")]), [Tool(lambda: 1, name="t")])
    with pytest.raises(ValueError, match="already has"):
        a.add(Tool(lambda: 2, name="t"))


def test_composite_refuses_to_contain_itself():
    a = Agent("a", "x", ScriptedPlanner([Final("")]))
    with pytest.raises(CycleError):
        a.add(a)


def test_composite_refuses_a_loop_through_a_grandchild():
    a = Agent("a", "x", ScriptedPlanner([Final("")]))
    b = Agent("b", "x", ScriptedPlanner([Final("")]))
    a.add(b)
    with pytest.raises(CycleError):
        b.add(a)


def test_composite_remove_and_child():
    team = make_team()
    assert team.child("maker").name == "maker"
    removed = team.remove("maker")
    assert removed.name == "maker" and team.child("maker") is None
    with pytest.raises(KeyError):
        team.remove("maker")


def test_one_tool_can_belong_to_two_teams():
    shared = Tool(lambda q: "ok", name="lookup")
    a = Agent("a", "x", ScriptedPlanner([Call("lookup", {"q": "1"}), Final("{lookup}")]), [shared])
    b = Agent("b", "x", ScriptedPlanner([Call("lookup", {"q": "2"}), Final("{lookup}")]), [shared])
    root = Parallel("root", "x", [a, b])
    result, ledger = run_tree(root, {"task": "t"})
    assert result.output == "a: ok\nb: ok"
    assert {"/".join(e.path) for e in ledger.events if e.what == "exit" and e.kind == "tool"} == {"root/a/lookup", "root/b/lookup"}


# ---------------------------------------------------------------- context, budget and depth

def test_context_child_is_one_level_deeper_and_shares_the_ledger():
    ctx = Context.root("r")
    kid = ctx.child("k")
    assert kid.path == ("r", "k") and kid.depth == 1 and kid.ledger is ctx.ledger


def test_budget_is_for_the_whole_run_so_a_deep_tool_stops_the_root():
    with pytest.raises(BudgetExceeded) as err:
        run_tree(make_team(), {"task": TASK}, Budget(max_usd=0.01))
    assert err.value.where() == "lesson_planner/researcher/fact_checker/space_agency"


def test_refused_work_is_not_counted_as_spent():
    team = make_team()
    ctx = Context.root(team.name, Budget(max_usd=0.01))
    with pytest.raises(BudgetExceeded):
        team.invoke({"task": TASK}, ctx)
    assert ctx.ledger.spent.usd <= 0.01


def test_budget_error_travels_up_through_every_level_in_the_trace():
    ctx = Context.root("lesson_planner", Budget(max_usd=0.01))
    with pytest.raises(BudgetExceeded):
        make_team().invoke({"task": TASK}, ctx)
    errors = ["/".join(e.path) for e in ctx.ledger.events if e.what == "error"]
    assert errors == ["lesson_planner/researcher/fact_checker/space_agency", "lesson_planner/researcher/fact_checker",
                      "lesson_planner/researcher", "lesson_planner"]


def test_depth_limit_is_checked_on_the_way_down():
    with pytest.raises(TooDeep) as err:
        run_tree(make_team(), {"task": TASK}, Budget(max_depth=2))
    assert err.value.where() == "lesson_planner/researcher/fact_checker/encyclopedia"


def test_depth_limit_catches_a_loop_that_add_could_not_see():
    echo = Agent("echo", "x", ScriptedPlanner([Call("echo", {"task": "{task}"})]))
    echo._children.append(echo)  # someone went round add(), as deserialisers and tests do
    with pytest.raises(TooDeep):
        run_tree(echo, {"task": "hello"}, Budget(max_depth=4, max_usd=10))


def test_usage_adds_up():
    assert Usage(1, 2, 3, 0.1) + Usage(1, 0, 7, 0.2) == Usage(2, 2, 10, 0.3)
    assert str(Usage(1, 2, 3, 0.5)) == "1 model + 2 tool calls, 3 tokens, $0.5000"


def test_prompt_tokens_grow_with_history():
    specs = [Spec("t", "a tool", ("q",))]
    assert prompt_tokens("a task", specs, [(Call("t", {"q": "x"}), "a long answer here")]) > prompt_tokens("a task", specs, [])


# ---------------------------------------------------------------- whole-tree operations

def test_render_draws_the_tree():
    text = tree.render(make_team())
    assert text.splitlines()[0] == "lesson_planner  [agent]"
    assert "│   └── fact_checker  [parallel]" in text
    assert text.splitlines()[-1] == "└── write_plan  [tool]"


def test_inventory_lists_every_tool_by_path_including_the_panels():
    inv = tree.inventory(make_team())
    assert len(inv) == 8
    assert "lesson_planner/researcher/fact_checker/space_agency" in inv


def test_inventory_keeps_two_tools_with_the_same_name_apart():
    inv = tree.inventory(make_team())
    assert "lesson_planner/researcher/search" in inv and "lesson_planner/maker/search" in inv


def test_a_new_kind_of_node_needs_no_change_to_tree_operations():
    class Approval(Component):
        """A person signs off before the child runs: a kind tree.py has never heard of."""
        kind = "approval"

        def __init__(self, child):
            self.name, self.description, self._child = "approve", "asks a person first", child

        def spec(self):
            return Spec(self.name, self.description, self._child.spec().params)

        def children(self):
            return (self._child,)

        def run(self, args, ctx):
            return self._child.invoke(args, ctx.child(self._child.name))

    wrapped = Approval(Tool(lambda q: "sent", name="send_email"))
    assert tree.inventory(wrapped) == ["approve/send_email"]
    assert "└── send_email  [tool]" in tree.render(wrapped)
    assert run_tree(wrapped, {"q": "hi"})[0].output == "sent"


def test_find_by_path():
    team = make_team()
    assert tree.find(team, "maker/search").description.startswith("Search a printables site")
    assert tree.find(team, "") is team
    with pytest.raises(KeyError):
        tree.find(team, "maker/nope")


def test_depth_of_the_team():
    assert tree.depth(make_team()) == 3


def test_validate_a_good_tree_is_empty():
    assert tree.validate(make_team()) == []
    tree.check(make_team())


def test_validate_finds_what_add_would_have_refused():
    a = Agent("a", "x", ScriptedPlanner([Final("")]), [Tool(lambda: 1, name="t")])
    a._children.append(Tool(lambda: 2, name="t"))
    a._children.append(a)
    a._children.append(Agent("empty", "x", ScriptedPlanner([Final("")])))
    problems = tree.validate(a)
    assert "a has two children called 't'" in problems
    assert "loop: a -> a" in problems
    assert "empty is an empty agent" in problems
    with pytest.raises(CycleError):
        tree.check(a)


def test_rollup_matches_each_results_usage():
    result, ledger = run_tree(make_team(), {"task": TASK})
    roll = tree.rollup(ledger.events)
    assert roll["lesson_planner"] == result.usage
    fc = roll["lesson_planner/researcher/fact_checker"]
    parts = roll["lesson_planner/researcher/fact_checker/encyclopedia"] + roll["lesson_planner/researcher/fact_checker/space_agency"]
    assert fc == parts


# ---------------------------------------------------------------- before.py: the characterisation tests

def test_before_gets_the_same_answer():
    text, _ = before.run_agent(make_before_team(), TASK)
    assert text == run_tree(make_team(), {"task": TASK})[0].output


def test_before_bug_1_reports_less_than_the_bill():
    _, reported = before.run_agent(make_before_team(), TASK)
    _, ledger = run_tree(make_team(), {"task": TASK})
    assert reported == pytest.approx(ledger.spent.usd - 0.003)  # the fact checker's two calls, never counted


def test_before_bug_2_inventory_misses_the_panels_tools():
    old = before.inventory(make_before_team())
    assert len(old) == 6
    assert not any("fact_checker" in p for p in old)


def test_before_bug_3_a_team_that_contains_itself_recurses_until_python_stops_it():
    echo = before.AgentDef("echo", "repeats", ScriptedPlanner([Call("echo", {"task": "{task}"})]))
    echo.members.append(echo)  # nothing stops this, and MAX_DEPTH never sees a depth above 1
    with pytest.raises(RecursionError):
        before.run_agent(echo, "hello")


def test_before_describe_refuses_a_kind_it_does_not_know():
    with pytest.raises(TypeError):
        before.describe(object())


# ---------------------------------------------------------------- the demo

def test_demo_runs_and_says_what_it_should():
    out = run()
    assert "two of these are whole teams" in out
    assert "tools for the security review (8)" in out
    assert "usage:  12 model + 8 tool calls" in out


def test_demo_compare_and_stops():
    assert "reported cost: $0.0126   actual bill: $0.0156" in compare()
    assert "BudgetExceeded at lesson_planner/researcher/fact_checker/space_agency" in stops()
    assert "TooDeep at lesson_planner/researcher/fact_checker/encyclopedia" in stops()
