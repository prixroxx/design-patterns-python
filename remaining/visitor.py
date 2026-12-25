"""Visitor: add operations to a tree of objects without adding methods to its classes.

A help-centre page, parsed, is a tree: sections holding paragraphs, code blocks, tables and more
sections. Many jobs walk that tree (render it, count its tokens, cut it into chunks for retrieval,
find what to redact), and none of them belongs in the node classes. Each job is a visitor: one
object with a method per kind of node.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import singledispatch


@dataclass
class Para:
    text: str


@dataclass
class Code:
    lang: str
    text: str


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]


@dataclass
class Section:
    title: str
    children: list = field(default_factory=list)


def page() -> Section:
    """The returns page of the help centre, as the parser hands it over."""
    return Section("Returns", [
        Para("You can return any toy within 30 days of delivery."),
        Section("Damaged toys", [
            Para("Send a photo of the damage and we'll refund you within five working days."),
            Table(["Item", "Refund"], [["Toy", "full price"], ["Delivery", "only if the toy arrived damaged"]]),
        ]),
        Section("Return labels", [
            Para("Print the label from your order page."),
            Code("text", "RETURN-1042-LBL"),
        ]),
    ])


# ------------------------------------------------------------------ the classic shape: a visit_ method per node class

class Visitor:
    """Dispatch on the node's class name, the way ast.NodeVisitor does. A node type nobody wrote a
    method for is an error, not a silent skip."""

    def visit(self, node, *args):
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise TypeError(f"{type(self).__name__} has no visit_{type(node).__name__}")
        return method(node, *args)


class Markdown(Visitor):
    def visit_Section(self, node: Section, depth: int = 1) -> str:
        parts = [f"{'#' * depth} {node.title}"]
        parts += [self.visit(c, depth + 1) if isinstance(c, Section) else self.visit(c) for c in node.children]
        return "\n\n".join(parts)

    def visit_Para(self, node: Para) -> str:
        return node.text

    def visit_Code(self, node: Code) -> str:
        return f"~~~{node.lang}\n{node.text}\n~~~"

    def visit_Table(self, node: Table) -> str:
        lines = ["| " + " | ".join(node.header) + " |", "|" + " --- |" * len(node.header)]
        return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in node.rows])


class Chunker(Visitor):
    """Chunks for retrieval: each leaf's text, with the path of headings above it, so a chunk
    about refunds still says it's about damaged toys."""

    def visit_Section(self, node: Section, path: tuple = ()) -> list[tuple[str, str]]:
        out = []
        for c in node.children:
            out += self.visit(c, path + (node.title,))
        return out

    def visit_Para(self, node: Para, path: tuple) -> list[tuple[str, str]]:
        return [(" > ".join(path), node.text)]

    def visit_Code(self, node: Code, path: tuple) -> list[tuple[str, str]]:
        return [(" > ".join(path), node.text)]

    def visit_Table(self, node: Table, path: tuple) -> list[tuple[str, str]]:
        # one chunk per row, each row spelled out with its column names
        return [(" > ".join(path), "; ".join(f"{h}: {v}" for h, v in zip(node.header, row))) for row in node.rows]


# ------------------------------------------------------------------ the Python ways: singledispatch and match

@singledispatch
def plain_text(node) -> str:
    raise TypeError(f"plain_text doesn't know {type(node).__name__}")


@plain_text.register
def _section(node: Section) -> str:
    return "\n".join([node.title] + [plain_text(c) for c in node.children])


@plain_text.register
def _para(node: Para) -> str:
    return node.text


@plain_text.register
def _code(node: Code) -> str:
    return node.text


@plain_text.register
def _table(node: Table) -> str:
    return "\n".join(" ".join(r) for r in [node.header] + node.rows)


def tokens(node) -> int:
    """A rough token count (words), written as one match statement."""
    match node:
        case Section(title=title, children=children):
            return len(title.split()) + sum(tokens(c) for c in children)
        case Para(text=text) | Code(text=text):
            return len(text.split())
        case Table(header=header, rows=rows):
            return sum(len(cell.split()) for row in [header, *rows] for cell in row)
        case _:
            raise TypeError(f"tokens doesn't know {type(node).__name__}")


# ------------------------------------------------------------------ before: an isinstance ladder per job

def before_chunks(node, path=()):
    if isinstance(node, Section):
        out = []
        for c in node.children:
            out += before_chunks(c, path + (node.title,))
        return out
    if isinstance(node, (Para, Code)):
        return [(" > ".join(path), node.text)]
    return []  # written before tables existed
