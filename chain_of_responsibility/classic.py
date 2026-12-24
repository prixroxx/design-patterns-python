"""The textbook (GoF) version: a four-year-old's question, passed along until someone can answer it.

The roles from the book:

    Handler           Helper: can answer a question, and knows who to ask next (its successor)
    ConcreteHandler   PictureBook, Dad, VideoShelf, LookItUpTogether
    Client            whoever asks: it only talks to the first helper in the line

Each helper either answers or passes the question on. The one asking never learns how many
helpers there were or which one answered, only the answer. That's the whole pattern: the sender
doesn't pick the receiver; the chain finds one.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    text: str
    topic: str


class Helper:
    """The handler. By default it passes the question to its successor, or gives up if there isn't one."""

    def __init__(self, successor: Helper | None = None) -> None:
        self.successor = successor

    def answer(self, question: Question) -> str | None:
        if self.successor is not None:
            return self.successor.answer(question)
        return None  # fell off the end of the chain: nobody could answer


class PictureBook(Helper):
    """Answers if the book has a page on it. Fast, and always available."""

    def __init__(self, pages: dict[str, str], successor: Helper | None = None) -> None:
        super().__init__(successor)
        self.pages = pages

    def answer(self, question: Question) -> str | None:
        if question.topic in self.pages:
            return f"the picture book: {self.pages[question.topic]}"
        return super().answer(question)


class Dad(Helper):
    """Answers maths and machines. Anything else, he's honest enough to pass on."""

    topics = {"maths", "machines", "3d printing"}

    def answer(self, question: Question) -> str | None:
        if question.topic in self.topics:
            return f"Dad: let me draw it for you ({question.topic})"
        return super().answer(question)


class VideoShelf(Helper):
    """Answers space and chemistry, at the cost of fifteen minutes of screen time."""

    topics = {"space", "chemistry"}

    def answer(self, question: Question) -> str | None:
        if question.topic in self.topics:
            return f"the video shelf: there's a good one on {question.topic}"
        return super().answer(question)


class LookItUpTogether(Helper):
    """The catch-all at the end. Put one here and no question ever falls off the chain."""

    def answer(self, question: Question) -> str | None:
        return "nobody knew: let's find out together tomorrow"


def ask(first: Helper, question: Question) -> str:
    """Client code. It knows the first helper and nothing else."""
    return first.answer(question) or "(no answer)"


def household() -> Helper:
    """The chain, built once: cheapest helper first, the catch-all last."""
    book = {"animals": "a spider has eight legs", "colours": "yellow and blue make green"}
    return PictureBook(book, Dad(VideoShelf(LookItUpTogether())))


if __name__ == "__main__":
    first = household()
    for q in (
        Question("How many legs does a spider have?", "animals"),
        Question("Why does the printer go back and forth?", "machines"),
        Question("What happens when the universe ends?", "space"),
        Question("Why is the sky blue?", "light"),
    ):
        print(f"{q.text:<44} -> {ask(first, q)}")
    print(f"{"(no catch-all) Why is the sky blue?":<44} -> "
          f"{ask(PictureBook({}, Dad(VideoShelf())), Question('Why is the sky blue?', 'light'))}")
