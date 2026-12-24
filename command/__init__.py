"""Design pattern series, part 7: Command.

An agent's tool calls as command objects: requests turned into things you can look at before they
run, queue until a person says yes, log, retry safely, undo, and roll back when a plan fails halfway.
Read the files in this order:

    classic.py      the textbook (GoF) version: a rangoli dot grid with undo, redo and a flower macro
    before.py       the tool-calling loop we start from: getattr, a retry loop and a dry_run flag
    shop.py         the receiver: a small workshop with orders, stock, tickets, emails and a payment gateway
    commands.py     Command and the six tools, the registry, and turning a model's tool call into a command
    runner.py       the invoker: a policy that approves, a queue, retries, a journal, undo and plan rollback
    demo.py         an end-to-end run, with the same cases through before.py for comparison
"""
