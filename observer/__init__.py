"""Design pattern series, part 2: Observer.

One agent run, watched by a terminal UI, a JSONL trace, a cost meter and a budget guard,
none of which the agent knows about. Read the files in this order:

    classic.py     the textbook (GoF) version: a 3D print job and its observers, pull model
    before.py      the agent loop we start from, with every watcher wired into it by hand
    events.py      what happened, as small frozen dataclasses (push model)
    bus.py         EventBus: subscribe, filter by type, unsubscribe, error isolation, re-entrancy, weak refs
    agent.py       a scripted model, two tools, and the Agent that publishes events
    observers.py   ConsoleStream, JsonlTrace, CostMeter, BudgetGuard, Recorder
    bridge.py      AsyncBridge: hand events to an asyncio consumer (an SSE or WebSocket handler)
    demo.py        an end-to-end run
"""
