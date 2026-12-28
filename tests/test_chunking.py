
import pytest

from src.ingestion.chunking import TextChunker


def sample_document(text):
    return {
        "text": text,
        "source": "sample.md",
        "source_path": "data/documents/sample.md",
        "page_number": None,
        "category": "testing",
        "file_type": "md"
    }


def test_chunker_initialization():
    chunker = TextChunker(500, 100)

    assert chunker.chunk_size == 500
    assert chunker.chunk_overlap == 100


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(0, 0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        TextChunker(100, 100)


def test_short_document():
    chunker = TextChunker(500, 100)

    chunks = chunker.chunk_document(
        sample_document("Machine learning is useful.")
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Machine learning is useful."


def test_chunk_metadata():
    chunker = TextChunker(500, 100)

    chunks = chunker.chunk_document(
        sample_document("Machine learning fundamentals.")
    )

    assert chunks[0]["source"] == "sample.md"
    assert chunks[0]["category"] == "testing"
    assert chunks[0]["page_number"] is None


def test_unique_chunk_ids():
    chunker = TextChunker(20, 5)

    text = " ".join(
        ["Machine learning studies data patterns."] * 50
    )

    chunks = chunker.chunk_document(sample_document(text))

    ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(ids) == len(set(ids))
    assert len(chunks) > 1


def test_chunk_token_limit():
    chunker = TextChunker(50, 10)

    text = " ".join(
        ["Machine learning and artificial intelligence."] * 100
    )

    chunks = chunker.chunk_document(sample_document(text))

    assert all(chunk["token_count"] <= 50 for chunk in chunks)
