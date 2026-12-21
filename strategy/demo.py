"""End to end: ingest one markdown guide with four strategies, then ask it one question.

    python -m strategy.demo          (from code/design-patterns/)

There's no embedding model here, on purpose: a tiny bag-of-words scorer stands in for
one, so the demo runs anywhere with plain Python. The point is the shape of the code:
the Ingestor and the retrieval step never change, only the strategy object does.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunking import FixedSizeChunker, MarkdownHeadingChunker, SentenceChunker, paragraphs
from .pipeline import Chunk, Document, Ingestor
from .registry import pick_strategy

GUIDE = Document(
    source="guides/first-layer.md",
    text="""# First-layer troubleshooting

Most failed prints fail in the first ten minutes. If the first layer is right, the rest
of the print usually is too. This guide covers the three problems I see most often on a
Bambu Lab P2S with PLA and PETG.

## Warping

Warping is when the corners of a print lift off the build plate. It happens because
plastic shrinks as it cools, and the top layers pull on the bottom ones. The fix is to
keep the first layer warm and stuck down: clean the plate with dish soap and water,
raise the bed temperature by five degrees, and close the enclosure door for PETG. A
brim of five millimetres gives the corners something to hold on to.

## Elephant's foot

Elephant's foot is when the bottom few layers bulge outwards. The first layer is
squashed too hard against a bed that is too hot. Lower the bed temperature by five
degrees or add a small elephant-foot compensation in the slicer.

## Stringing

Stringing leaves thin hairs between parts of a print. It is a travel problem, not a
first-layer problem, but it shows up in the same complaints. Dry the filament, then
raise retraction a little at a time.
""",
)

QUESTION = "why do the corners of my print lift off the plate"
ANSWER_HINT = "plastic shrinks as it cools"

_STOP = set("a an and the of to is it in on my do why when for by with as be or at".split())


def _bag(text: str) -> Counter:
    return Counter(w for w in re.findall(r"[a-z']+", text.lower()) if w not in _STOP)


def score(query: str, chunk: Chunk) -> float:
    """Cosine similarity of word counts. A stand-in for an embedding model, nothing more."""
    q, c = _bag(query), _bag(chunk.text)
    dot = sum(q[w] * c[w] for w in q)
    norm = math.sqrt(sum(v * v for v in q.values())) * math.sqrt(sum(v * v for v in c.values()))
    return dot / norm if norm else 0.0


def top_chunk(chunks: list[Chunk], query: str) -> Chunk:
    return max(chunks, key=lambda ch: score(query, ch))


def compare() -> list[dict]:
    strategies = [
        FixedSizeChunker(size=200, overlap=20),
        SentenceChunker(max_chars=200),
        paragraphs,
        MarkdownHeadingChunker(max_chars=600),
    ]
    ingestor = Ingestor(strategies[0])
    rows = []
    for s in strategies:
        ingestor.strategy = s  # the only line that changes between runs
        chunks = ingestor.ingest(GUIDE)
        best = top_chunk(chunks, QUESTION)
        rows.append(
            {
                "strategy": s.name,
                "chunks": len(chunks),
                "avg_chars": round(sum(len(c.text) for c in chunks) / len(chunks)),
                "best": best,
                "has_answer": ANSWER_HINT in best.text.replace("\n", " "),
                "all": chunks,
            }
        )
    return rows


def main() -> None:
    print(f"Question: {QUESTION}\n")
    for row in compare():
        best = row["best"]
        label = best.meta.get("section", "-")
        print(f"{row['strategy']:<42} {row['chunks']:>2} chunks, avg {row['avg_chars']:>3} chars")
        print(f"    best chunk #{best.index} (section: {label}), contains the answer: {row['has_answer']}")
        print("    " + best.text.replace("\n", " ")[:110] + "...\n")
    auto = pick_strategy(GUIDE)
    print(f"pick_strategy({GUIDE.source!r}) -> {auto.name}")


if __name__ == "__main__":
    main()
