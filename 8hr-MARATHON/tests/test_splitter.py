import pytest

from app.ingestion.chunking.splitter import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_small_paragraphs_are_packed_together():
    text = "alpha one.\n\nbeta two.\n\ngamma three."
    assert chunk_text(text, chunk_size=100, overlap=10) == ["alpha one.\n\nbeta two.\n\ngamma three."]


def test_no_chunk_exceeds_chunk_size_even_for_giant_paragraph():
    # One 10k-char paragraph with no blank lines (typical of PDF extraction).
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_all_content_is_preserved():
    words = [f"w{i}" for i in range(3000)]
    chunks = chunk_text(" ".join(words), chunk_size=400, overlap=40)
    seen = set(" ".join(chunks).split())
    assert set(words) <= seen


def test_consecutive_chunks_overlap():
    paras = [f"Paragraph {i} " + "x" * 80 + f" end{i}." for i in range(20)]
    chunks = chunk_text("\n\n".join(paras), chunk_size=300, overlap=60)
    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:]):
        # The start of each chunk should repeat text from the end of the previous one.
        assert nxt.split("\n\n")[0] in prev


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)
