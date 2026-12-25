"""Where we start: one request class with a constructor that grew to fourteen arguments.

It began as ChatRequest(model, messages). Every feature since added an argument at the end, with
a default, so that no existing caller broke. Three functions build requests with it: the support
agent, the order-issue extractor and the nightly summary. Each was written by someone else, in
a hurry, from the signature.

It passes a demo. It has four bugs, all found by tests that just pin down what it does (see the
end of tests/test_builder.py). None of them is in a line that looks wrong.
"""
from __future__ import annotations

from .presets import LOOKUP_ORDER, ORDER_ISSUE, START_RETURN, SUPPORT_SYSTEM
from .provider import Client, Provider, Reply


class ChatRequest:
    def __init__(self, model, messages, system=None, temperature=1.0, max_tokens=1024, top_p=None,
                 stop=[], tools=[], tool_choice="auto", response_format="text", json_schema=None,
                 metadata={}, timeout=30, retries=2):
        self.model = model
        self.messages = messages
        self.system = system
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.stop = stop
        self.tools = tools
        self.tool_choice = tool_choice
        self.response_format = response_format
        self.json_schema = json_schema
        self.metadata = metadata
        self.timeout = timeout
        self.retries = retries

    def to_payload(self) -> dict:
        payload = {"model": self.model, "messages": self.messages, "max_tokens": self.max_tokens,
                   "temperature": self.temperature}
        if self.system:
            payload["system"] = self.system
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.stop:
            payload["stop"] = self.stop
        if self.tools:
            payload["tools"] = [t.to_json() for t in self.tools]
            if self.tool_choice in ("auto", "none", "required"):
                payload["tool_choice"] = {"type": "any" if self.tool_choice == "required" else self.tool_choice}
        if self.response_format == "json_schema":
            payload["response_format"] = {"type": "json_schema", "name": "reply", "schema": self.json_schema}
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload


def support_agent(question: str, user_id: str) -> ChatRequest:
    """One agent turn. It must look the order up before it says anything about it."""
    req = ChatRequest("small", [{"role": "user", "content": question}], SUPPORT_SYSTEM, temperature=0.2,
                      max_tokens=400, tools=[LOOKUP_ORDER, START_RETURN], tool_choice="lookup_order")
    req.metadata["user_id"] = user_id  # for the logs
    return req


def extract_order(text: str) -> ChatRequest:
    """Pull the order number, the problem and what the customer wants out of an email. Extraction
    is slow, so give it a long timeout and a few retries."""
    return ChatRequest("small", [{"role": "user", "content": text}],
                       "Extract the fields from the customer's message. Reply with JSON only.",
                       0.0, 400, None, [], [], "auto", "json_schema", ORDER_ISSUE, {}, 3, 30)


def summarise(conversation: str) -> ChatRequest:
    """The nightly summary for the support lead."""
    return ChatRequest("small", [{"role": "user", "content": conversation}],
                       "Summarise the conversation for the support lead.", temperature=0.3, max_tokens=4000)


def send(provider: Provider, request: ChatRequest) -> Reply:
    return Client(provider).send(request)
