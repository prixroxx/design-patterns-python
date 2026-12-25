"""Design pattern series, part 9: State.

An agent run's lifecycle (planning, acting, waiting for a human, done) as state objects: each state
decides which events it accepts and what comes next, so a late approval, a stale flag or a run that
never stops can't sneak through a pile of `if status ==`. Read the files in this order:

    classic.py      the textbook (GoF) version: our 3D printer, which heats, prints, pauses and finishes
    before.py       the agent loop we start from: a `status` string and an `if` in every method, with three bugs
    tools.py        the tools the agent can call: a small workshop with orders, refunds and an outbox
    actions.py      what the planner can ask for (Think, ToolCall, Finish), and a scripted planner
    states.py       State, and the four states: Planning, Acting, WaitingForHuman and Done
    agent.py        AgentRun, the context: events in, state objects decide, transitions logged and saved
    table.py        the same lifecycle as a transition table: checked, drawn, and compared with the classes
    demo.py         an end-to-end run of five stories, with the same stories through before.py
"""
