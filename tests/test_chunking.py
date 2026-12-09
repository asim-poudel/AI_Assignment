import pytest

from app.schemas.documents import ChunkStrategy
from app.services.chunking import FixedSizeChunker, RecursiveChunker, get_chunker


def test_fixed_chunker_produces_overlapping_windows() -> None:
    text = "".join(chr(ord("a") + i % 26) for i in range(250))
    chunks = FixedSizeChunker(chunk_size=100, chunk_overlap=20).split(text)

    assert [len(c) for c in chunks] == [100, 100, 90]
    assert chunks[0][-20:] == chunks[1][:20]  # overlap carried over
    assert chunks[-1].endswith(text[-10:])


def test_recursive_chunker_respects_paragraph_boundaries() -> None:
    paragraphs = [f"Paragraph {i}. " + "word " * 15 for i in range(6)]
    text = "\n\n".join(p.strip() for p in paragraphs)
    chunks = RecursiveChunker(chunk_size=200, chunk_overlap=0).split(text)

    assert all(len(c) <= 200 for c in chunks)
    # No paragraph is split across chunks.
    for p in paragraphs:
        assert any(p.strip() in c for c in chunks)


def test_recursive_chunker_falls_back_to_finer_separators() -> None:
    sentence = "This is a sentence about chunking. "
    text = sentence * 30  # one long paragraph, no newlines
    chunks = RecursiveChunker(chunk_size=120, chunk_overlap=40).split(text)

    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    assert all(c.endswith(".") for c in chunks)  # split on sentence boundaries


def test_recursive_chunker_hard_splits_unbroken_text() -> None:
    chunks = RecursiveChunker(chunk_size=50, chunk_overlap=0).split("x" * 175)
    assert [len(c) for c in chunks] == [50, 50, 50, 25]


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [(ChunkStrategy.FIXED, FixedSizeChunker), (ChunkStrategy.RECURSIVE, RecursiveChunker)],
)
def test_factory_returns_selected_strategy(strategy: ChunkStrategy, expected: type) -> None:
    assert isinstance(get_chunker(strategy, 100, 10), expected)


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=100)
