"""Interpreter: a small language, with one class per grammar rule that knows how to evaluate itself.

Users of the search API can narrow results with a filter on document metadata:

    kind = "faq" and (year >= 2025 or tag in ("returns", "refunds")) and not draft = 1

Parsed, that's a tree of `Cmp`, `In`, `And`, `Or` and `Not` nodes, and each node's `matches(meta)`
is the meaning of its rule. The server wraps the user's tree in its own `And` with the tenant, as a
tree, so no amount of cleverness in the string can get out of it.
"""
from __future__ import annotations

import operator
import re
from dataclasses import dataclass

OPS = {"=": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
FIELDS = {"tenant", "kind", "year", "tag", "draft"}


# ------------------------------------------------------------------ the grammar, one class per rule

@dataclass(frozen=True)
class Cmp:
    field: str
    op: str
    value: str | int

    def matches(self, meta: dict) -> bool:
        if self.field not in meta:
            return False  # a missing field matches nothing, not even !=
        have = meta[self.field]
        if type(have) is not type(self.value):
            return False  # "2025" and 2025 aren't equal, and aren't ordered either
        return OPS[self.op](have, self.value)

    def __str__(self) -> str:
        return f"{self.field} {self.op} {_lit(self.value)}"


@dataclass(frozen=True)
class In:
    field: str
    values: tuple

    def matches(self, meta: dict) -> bool:
        have = meta.get(self.field)
        if isinstance(have, (list, tuple, set)):
            return any(h in self.values for h in have)
        return have in self.values

    def __str__(self) -> str:
        return f"{self.field} in ({', '.join(_lit(v) for v in self.values)})"


@dataclass(frozen=True)
class And:
    left: object
    right: object

    def matches(self, meta: dict) -> bool:
        return self.left.matches(meta) and self.right.matches(meta)

    def __str__(self) -> str:
        return f"({self.left} and {self.right})"


@dataclass(frozen=True)
class Or:
    left: object
    right: object

    def matches(self, meta: dict) -> bool:
        return self.left.matches(meta) or self.right.matches(meta)

    def __str__(self) -> str:
        return f"({self.left} or {self.right})"


@dataclass(frozen=True)
class Not:
    inner: object

    def matches(self, meta: dict) -> bool:
        return not self.inner.matches(meta)

    def __str__(self) -> str:
        return f"not {self.inner}"


def _lit(v) -> str:
    return f'"{v}"' if isinstance(v, str) else str(v)


# ------------------------------------------------------------------ the parser: text to tree

class FilterError(ValueError):
    pass


TOKEN = re.compile(r'\s*(?:(?P<num>\d+)|"(?P<str>[^"\\]*)"|(?P<op>!=|<=|>=|[=<>(),])|(?P<word>[A-Za-z_]\w*))')


def tokenize(text: str) -> list[tuple[str, str | int, int]]:
    out, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise FilterError(f"can't read {text[pos:pos + 12]!r} at {pos}")
        kind = m.lastgroup
        raw = m.group(kind)
        out.append((kind, int(raw) if kind == "num" else raw, m.start(kind)))
        pos = m.end()
    return out


class Parser:
    """Recursive descent, one method per rule, lowest precedence first: or, and, not, atom."""

    def __init__(self, text: str, fields: set[str] = FIELDS, max_nodes: int = 50) -> None:
        self.toks = tokenize(text)
        self.i = 0
        self.fields, self.max_nodes, self.nodes = fields, max_nodes, 0

    def parse(self):
        if not self.toks:
            raise FilterError("empty filter")
        node = self.or_()
        if self.i < len(self.toks):
            raise FilterError(f"unexpected {self.toks[self.i][1]!r} at {self.toks[self.i][2]}")
        return node

    def peek(self, value=None):
        if self.i < len(self.toks) and (value is None or self.toks[self.i][1] == value):
            return self.toks[self.i]
        return None

    def take(self, kind=None, value=None):
        tok = self.peek()
        if tok is None or (kind and tok[0] != kind) or (value is not None and tok[1] != value):
            want = repr(value) if value is not None else kind
            got = f"{tok[1]!r} at {tok[2]}" if tok else "the end"
            raise FilterError(f"expected {want}, got {got}")
        self.i += 1
        return tok

    def node(self, n):
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise FilterError(f"filter too long (more than {self.max_nodes} parts)")
        return n

    def or_(self):
        left = self.and_()
        while self.peek("or"):
            self.take()
            left = self.node(Or(left, self.and_()))
        return left

    def and_(self):
        left = self.not_()
        while self.peek("and"):
            self.take()
            left = self.node(And(left, self.not_()))
        return left

    def not_(self):
        if self.peek("not"):
            self.take()
            return self.node(Not(self.not_()))
        return self.atom()

    def atom(self):
        if self.peek("("):
            self.take()
            inner = self.or_()
            self.take("op", ")")
            return inner
        _, name, pos = self.take("word")
        if name not in self.fields:
            raise FilterError(f"unknown field {name!r} at {pos} (try one of: {', '.join(sorted(self.fields))})")
        if self.peek("in"):
            self.take()
            self.take("op", "(")
            values = [self.value()]
            while self.peek(","):
                self.take()
                values.append(self.value())
            self.take("op", ")")
            return self.node(In(name, tuple(values)))
        _, op, pos = self.take("op")
        if op not in OPS:
            raise FilterError(f"expected a comparison after {name!r}, got {op!r} at {pos}")
        return self.node(Cmp(name, op, self.value()))

    def value(self):
        tok = self.peek()
        if tok and tok[0] in ("num", "str"):
            self.i += 1
            return tok[1]
        raise FilterError(f"expected a number or a \"string\", got {tok[1]!r} at {tok[2]}" if tok else "expected a value, got the end")


def parse(text: str):
    return Parser(text).parse()


def search(docs: list[dict], user_filter: str, *, tenant: str) -> list[str]:
    """The server's rule goes round the user's tree, so it always applies, whatever the string says."""
    rule = And(Cmp("tenant", "=", tenant), parse(user_filter)) if user_filter.strip() else Cmp("tenant", "=", tenant)
    return [d["id"] for d in docs if rule.matches(d)]


# ------------------------------------------------------------------ a second interpretation of the same tree

def to_store(node) -> dict:
    """The same tree, translated for a vector store that takes Mongo-style filters."""
    match node:
        case Cmp(field=f, op=op, value=v):
            return {f: {{"=": "$eq", "!=": "$ne", "<": "$lt", "<=": "$lte", ">": "$gt", ">=": "$gte"}[op]: v}}
        case In(field=f, values=vs):
            return {f: {"$in": list(vs)}}
        case And(left=a, right=b):
            return {"$and": [to_store(a), to_store(b)]}
        case Or(left=a, right=b):
            return {"$or": [to_store(a), to_store(b)]}
        case Not(inner=x):
            return {"$nor": [to_store(x)]}
    raise TypeError(f"to_store doesn't know {type(node).__name__}")


DOCS = [
    {"id": "lbl-returns", "tenant": "layerbylayer", "kind": "faq", "year": 2026, "tag": ["returns"], "draft": 0},
    {"id": "lbl-refunds", "tenant": "layerbylayer", "kind": "faq", "year": 2024, "tag": ["refunds"], "draft": 0},
    {"id": "lbl-pla", "tenant": "layerbylayer", "kind": "guide", "year": 2025, "tag": ["materials"], "draft": 0},
    {"id": "lbl-new-policy", "tenant": "layerbylayer", "kind": "faq", "year": 2026, "tag": ["returns"], "draft": 1},
    {"id": "bb-returns", "tenant": "brightbricks", "kind": "faq", "year": 2026, "tag": ["returns"], "draft": 0},
    {"id": "bb-pricing", "tenant": "brightbricks", "kind": "internal", "year": 2026, "tag": ["pricing"], "draft": 0},
]


# ------------------------------------------------------------------ before: let Python do it

def before_search(docs: list[dict], user_filter: str, *, tenant: str) -> list[str]:
    rule = f"tenant == {tenant!r} and {user_filter}"  # glued together as text
    return [d["id"] for d in docs if eval(rule, {"__builtins__": {}}, dict(d))]
