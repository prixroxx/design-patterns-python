import pytest

from strategy import (
    ChunkingStrategy,
    Document,
    FixedSizeChunker,
    Ingestor,
    MarkdownHeadingChunker,
    SentenceChunker,
    Span,
    build_strategy,
    pick_strategy,
    strategy,
)
from strategy.before import chunk_document
from strategy.chunking import paragraphs
from strategy.demo import GUIDE, compare

TEXT = GUIDE.text.strip()

ALL = [
    FixedSizeChunker(120, 20),
    FixedSizeChunker(50, 0),
    SentenceChunker(150),
    SentenceChunker(40),
    MarkdownHeadingChunker(300),
    MarkdownHeadingChunker(120, inner=FixedSizeChunker(60, 10)),
    paragraphs,
]


# ---------------------------------------------------------------- one contract, every strategy


@pytest.mark.parametrize("s", ALL, ids=lambda s: s.name)
def test_every_strategy_honours_the_contract(s):
    assert isinstance(s, ChunkingStrategy)
    spans = s.split(TEXT)
    assert spans, "a non-empty text gives at least one span"
    starts = [sp.start for sp in spans]
    assert starts == sorted(starts)
    for sp in spans:
        assert 0 <= sp.start < sp.end <= len(TEXT)


@pytest.mark.parametrize("s", ALL, ids=lambda s: s.name)
def test_no_words_are_lost(s):
    """Every word of the text lands in at least one chunk."""
    covered = set()
    for sp in s.split(TEXT):
        covered.update(range(sp.start, sp.end))
    lost = [i for i, ch in enumerate(TEXT) if not ch.isspace() and i not in covered]
    assert lost == []


@pytest.mark.parametrize("s", ALL, ids=lambda s: s.name)
def test_empty_text_gives_no_spans(s):
    assert s.split("") == []


# ---------------------------------------------------------------- each strategy's own promise


def test_fixed_windows_overlap_by_the_given_amount():
    spans = FixedSizeChunker(100, 25).split("x" * 260)
    assert [(s.start, s.end) for s in spans] == [(0, 100), (75, 175), (150, 250), (225, 260)]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_fixed_rejects_bad_settings(size, overlap):
    with pytest.raises(ValueError):
        FixedSizeChunker(size, overlap)


def test_sentence_chunks_respect_max_and_end_on_a_sentence():
    s = SentenceChunker(150)
    for sp in s.split(TEXT):
        piece = TEXT[sp.start : sp.end]
        assert len(piece) <= 150
    text = "One. Two is longer. Three!"
    assert [text[x.start : x.end] for x in SentenceChunker(14).split(text)] == ["One.", "Two is longer.", "Three!"]


def test_sentence_cuts_a_monster_sentence():
    text = "word " * 100  # 500 characters, no full stop anywhere
    spans = SentenceChunker(80).split(text)
    assert all(sp.end - sp.start <= 80 for sp in spans)


def test_markdown_labels_sections_with_their_heading_path():
    chunks = Ingestor(MarkdownHeadingChunker(600)).ingest(GUIDE)
    sections = [c.meta.get("section") for c in chunks]
    assert sections == [
        "First-layer troubleshooting",
        "First-layer troubleshooting > Warping",
        "First-layer troubleshooting > Elephant's foot",
        "First-layer troubleshooting > Stringing",
    ]


def test_markdown_hands_long_sections_to_its_inner_strategy():
    inner = FixedSizeChunker(100, 0)
    chunks = Ingestor(MarkdownHeadingChunker(200, inner=inner)).ingest(GUIDE)
    warping = [c for c in chunks if c.meta.get("section", "").endswith("Warping")]
    assert len(warping) > 1
    assert all(len(c.text) <= 100 for c in warping)


def test_function_strategy():
    @strategy("lines")
    def lines(text):
        out, pos = [], 0
        for line in text.split("\n"):
            if line:
                out.append((pos, pos + len(line)))
            pos += len(line) + 1
        return out

    assert isinstance(lines, ChunkingStrategy)
    chunks = Ingestor(lines).ingest(Document("x.txt", "a\nbb\n\nccc"))
    assert [c.text for c in chunks] == ["a", "bb", "ccc"]
    assert chunks[0].strategy == "lines"


# ---------------------------------------------------------------- the context


class Recording:
    """A fake strategy. Testing the context doesn't need a real one."""

    name = "recording"

    def __init__(self, spans):
        self.spans, self.seen = spans, []

    def split(self, text):
        self.seen.append(text)
        return self.spans


def test_ingestor_normalises_then_labels_chunks():
    fake = Recording([Span(0, 5, {"k": "v"}), Span(5, 11)])
    chunks = Ingestor(fake).ingest(Document("a.txt", "  hello world\r\n"))
    assert fake.seen == ["hello world"]
    assert [(c.index, c.start, c.end, c.text) for c in chunks] == [(0, 0, 5, "hello"), (1, 6, 11, "world")]
    assert chunks[0].meta == {"k": "v"} and chunks[0].id == "a.txt#0"
    assert {c.strategy for c in chunks} == {"recording"}


def test_ingestor_drops_tiny_chunks():
    chunks = Ingestor(Recording([Span(0, 2), Span(2, 12)]), min_chars=3).ingest(Document("a", "hi there you"))
    assert [c.text for c in chunks] == ["there you"]
    assert chunks[0].index == 0


@pytest.mark.parametrize("bad", [[Span(0, 99)], [Span(3, 3)], [Span(5, 8), Span(0, 2)]])
def test_ingestor_rejects_a_strategy_that_breaks_the_contract(bad):
    with pytest.raises(ValueError):
        Ingestor(Recording(bad)).ingest(Document("a", "0123456789"))


def test_strategy_can_be_swapped_at_run_time_but_not_for_junk():
    ing = Ingestor(FixedSizeChunker(50, 0))
    n_fixed = len(ing.ingest(GUIDE))
    ing.strategy = MarkdownHeadingChunker(600)
    assert len(ing.ingest(GUIDE)) == 4 != n_fixed
    with pytest.raises(TypeError):
        ing.strategy = "markdown"


# ---------------------------------------------------------------- choosing a strategy


def test_build_from_config():
    s = build_strategy({"strategy": "markdown", "max_chars": 300, "inner": {"strategy": "fixed", "size": 80, "overlap": 8}})
    assert isinstance(s, MarkdownHeadingChunker) and isinstance(s.inner, FixedSizeChunker)
    assert s.inner.size == 80
    assert build_strategy({"strategy": "paragraph"}) is paragraphs
    with pytest.raises(ValueError):
        build_strategy({"strategy": "vibes"})


@pytest.mark.parametrize(
    "source,cls",
    [("a/b.md", MarkdownHeadingChunker), ("NOTES.TXT", SentenceChunker), ("x.log", FixedSizeChunker), ("x.pdf", FixedSizeChunker)],
)
def test_pick_by_extension(source, cls):
    assert isinstance(pick_strategy(Document(source, "")), cls)


# ---------------------------------------------------------------- the refactor kept behaviour
# A characterisation test: before touching the if/elif code, pin down what it does, then
# check the new classes do the same. It earned its keep: it caught one real difference.


def _words(chunks):
    return [" ".join(c.split()) for c in chunks]


def test_refactor_matches_the_old_fixed_mode():
    old = chunk_document(GUIDE.text, "fixed", size=120, overlap=20)
    assert [c.text for c in Ingestor(FixedSizeChunker(120, 20)).ingest(GUIDE)] == old


def test_refactor_matches_the_old_sentence_mode_when_sentences_fit():
    old = chunk_document(GUIDE.text, "sentence", max_chars=300)
    assert _words(c.text for c in Ingestor(SentenceChunker(300)).ingest(GUIDE)) == _words(old)


def test_the_old_sentence_mode_broke_its_own_size_limit():
    """The difference the characterisation test found. A sentence longer than max_chars
    sailed through the old code as one oversized chunk. The new SentenceChunker cuts it."""
    old = chunk_document(GUIDE.text, "sentence", max_chars=150)
    assert max(len(c) for c in old) > 150
    new = Ingestor(SentenceChunker(150)).ingest(GUIDE)
    assert max(len(c.text) for c in new) <= 150


def test_demo_runs_and_section_aware_strategies_find_the_answer():
    rows = {r["strategy"].split("(")[0]: r for r in compare()}
    assert rows["markdown"]["has_answer"]
    assert rows["markdown"]["best"].meta["section"].endswith("Warping")
