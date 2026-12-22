"""Where we start: an agent loop with every watcher wired in by hand.

It streams to the terminal, writes a trace, adds up cost and enforces a budget, all
inside the loop. It works. Now try adding a WebSocket for the UI, or turning the trace off
in tests, or reusing the loop in a batch job that must not print anything.
"""
from __future__ import annotations

import json
import sys
import time

PRICES = {"scripted-mini": (0.15, 0.60)}  # USD per million tokens, input and output (made-up numbers)


def run_agent(model, tools, task, *, trace_path="trace.jsonl", budget_usd=0.05, out=sys.stdout):
    messages = [{"role": "user", "content": task}]
    cost = 0.0
    with open(trace_path, "a") as trace:
        trace.write(json.dumps({"type": "start", "task": task, "t": time.time()}) + "\n")
        for step in range(1, 9):
            reply = None
            for piece in model.stream(messages):
                if isinstance(piece, str):
                    out.write(piece)  # UI
                    out.flush()
                else:
                    reply = piece
            p_in, p_out = PRICES.get(model.name, (0.0, 0.0))  # cost meter
            cost += (reply.input_tokens * p_in + reply.output_tokens * p_out) / 1_000_000
            trace.write(json.dumps({"type": "llm", "step": step, "in": reply.input_tokens,
                                    "out": reply.output_tokens, "cost": cost}) + "\n")  # trace
            if cost > budget_usd:  # budget guard
                out.write("\n[stopped: over budget]\n")
                trace.write(json.dumps({"type": "cancelled", "cost": cost}) + "\n")
                return None
            if reply.tool is None:
                out.write("\n")
                trace.write(json.dumps({"type": "done", "answer": reply.text}) + "\n")
                return reply.text
            out.write(f"\n  -> {reply.tool}({reply.args})\n")  # UI again
            result = tools[reply.tool](**reply.args)
            trace.write(json.dumps({"type": "tool", "tool": reply.tool, "result": result}) + "\n")
            messages.append({"role": "assistant", "content": reply.text, "tool": reply.tool})
            messages.append({"role": "tool", "content": str(result)})
    return None
