"""The example team: a homeschool lesson planner, built as a tree of agents and tools.

    lesson_planner            agent: plans a week of lessons
    ├── calendar              tool: free slots in the week
    ├── researcher            agent: finds a few true, simple facts
    │   ├── search            tool: a web search
    │   ├── read_page         tool: reads one result
    │   └── fact_checker      parallel: asks two sources the same question
    │       ├── encyclopedia  tool
    │       └── space_agency  tool
    ├── maker                 agent: finds something to 3D print for it
    │   ├── search            tool: searches a printables site (yes, also called search)
    │   └── estimate_print    tool: print time and filament
    └── write_plan            tool: writes the plan down

The tools are fakes with fixed answers, and the agents follow scripts, so every run is the same.
The facts are real, though: the Sun really does hold about 99.8% of the solar system's mass.
"""
from __future__ import annotations

from .agents import Agent, Call, Final, Parallel, ScriptedPlanner
from .tools import Tool

TASK = "Plan next week's lessons on the solar system for a four-year-old who loves planets"
CLAIM = "The Sun holds about 99.8% of the mass of the solar system"

PAGES = {
    "Our Solar System": "Eight planets go round the Sun. The Sun holds about 99.8% of all the mass in the solar system.",
    "Planet sizes": "Jupiter is so big that more than a thousand Earths would fit inside it.",
}


# ------------------------------------------------------------------ the tools (plain functions)

def free_slots(week: str) -> str:
    """Free lesson slots in a week."""
    return "Mon 10:00, Wed 10:00, Fri 16:00"


def web_search(query: str) -> str:
    """Search the web. Returns page titles."""
    return "3 results: Our Solar System; Planet sizes; The Sun for kids"


def read_page(title: str) -> str:
    """Read one search result by its title."""
    return PAGES.get(title, f"no page called {title!r}")


def encyclopedia(claim: str) -> str:
    """Check a claim against an encyclopedia."""
    return "yes" if "99.8%" in claim else "not found"


def space_agency(claim: str) -> str:
    """Check a claim against a space agency's fact sheets."""
    return "yes" if "99.8%" in claim else "not found"


def agree(answers: dict[str, str]) -> str:
    """fact_checker's join: confirmed only if every source says yes."""
    yes = [k for k, v in answers.items() if v == "yes"]
    return f"confirmed by {len(yes)} of {len(answers)} sources" if len(yes) == len(answers) else "disputed: leave it out"


def printables_search(query: str) -> str:
    """Search a printables site for models to print."""
    return "found: three-ring orrery (4 parts); planet size ladder (8 parts)"


def estimate_print(model: str) -> str:
    """Estimate print time and filament for a model."""
    return {"three-ring orrery": "3 h 40 min, 58 g of PLA"}.get(model, "unknown model")


def write_plan(notes: str) -> str:
    """Write the week's plan to the family notebook."""
    return f"saved 3 sessions ({len(notes.split())} words of notes)"


# ------------------------------------------------------------------ the scripts (what each pretend model does)

PLANNER_SCRIPT = [
    Call("calendar", {"week": "next week"}),
    Call("researcher", {"task": "Find three true, simple facts about the solar system for a four-year-old"}),
    Call("maker", {"task": "Find something to 3D print that shows the planets going round the Sun"}),
    Call("write_plan", {"notes": "Slots: {calendar}. Facts: {researcher}. Make: {maker}."}),
    Final("Done: {write_plan}. Mon: the Sun and the planets. Wed: print the orrery together. Fri: spin it."),
]

RESEARCHER_SCRIPT = [
    Call("search", {"query": "{task}"}),
    Call("read_page", {"title": "Our Solar System"}),
    Call("fact_checker", {"claim": CLAIM}),
    Final("{read_page} ({fact_checker})"),
]

MAKER_SCRIPT = [
    Call("search", {"query": "solar system orrery for kids"}),
    Call("estimate_print", {"model": "three-ring orrery"}),
    Final("Print the three-ring orrery: {estimate_print}"),
]

PRICES = {"search": 0.005, "read_page": 0.001, "encyclopedia": 0.001, "space_agency": 0.002}


def make_team() -> Agent:
    """The whole tree. The root is an Agent, and so is a part of it: from outside, all one thing."""
    researcher = Agent("researcher", "Finds a few true, simple facts on a topic, checked against two sources",
                       ScriptedPlanner(RESEARCHER_SCRIPT), [
                           Tool(web_search, name="search", usd=PRICES["search"]),
                           Tool(read_page, usd=PRICES["read_page"]),
                           Parallel("fact_checker", "Checks one claim against two sources at once", [
                               Tool(encyclopedia, usd=PRICES["encyclopedia"]),
                               Tool(space_agency, usd=PRICES["space_agency"]),
                           ], params=("claim",), join=agree),
                       ])
    maker = Agent("maker", "Finds something to 3D print for a lesson, with its print time",
                  ScriptedPlanner(MAKER_SCRIPT), [
                      Tool(printables_search, name="search"),
                      Tool(estimate_print),
                  ])
    return Agent("lesson_planner", "Plans a week of homeschool lessons", ScriptedPlanner(PLANNER_SCRIPT), [
        Tool(free_slots, name="calendar"),
        researcher,
        maker,
        Tool(write_plan),
    ], usd_per_1k=0.01)


def make_before_team():
    """The same team, built from before.py's three kinds of member."""
    from . import before as b
    researcher = b.AgentDef("researcher", "Finds a few true, simple facts on a topic, checked against two sources",
                            ScriptedPlanner(RESEARCHER_SCRIPT), [
                                b.ToolDef("search", web_search, PRICES["search"]),
                                b.ToolDef("read_page", read_page, PRICES["read_page"]),
                                b.PanelDef("fact_checker", "Checks one claim against two sources at once", [
                                    b.ToolDef("encyclopedia", encyclopedia, PRICES["encyclopedia"]),
                                    b.ToolDef("space_agency", space_agency, PRICES["space_agency"]),
                                ], agree),
                            ])
    maker = b.AgentDef("maker", "Finds something to 3D print for a lesson, with its print time",
                       ScriptedPlanner(MAKER_SCRIPT), [
                           b.ToolDef("search", printables_search),
                           b.ToolDef("estimate_print", estimate_print),
                       ])
    return b.AgentDef("lesson_planner", "Plans a week of homeschool lessons", ScriptedPlanner(PLANNER_SCRIPT), [
        b.ToolDef("calendar", free_slots), researcher, maker, b.ToolDef("write_plan", write_plan),
    ], usd_per_1k=0.01)
