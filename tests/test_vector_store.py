import numpy as np
import pytest

from src.retrieval.vector_store import ChromaVectorStore


def test_add_and_count_chunks(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_chunks",
    )

    vectors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    added = store.add_chunks(
        ids=["chunk-1", "chunk-2"],
        documents=["Machine learning introduction", "Database fundamentals"],
        metadatas=[
            {"source": "ml.md", "page_number": None},
            {"source": "db.md", "page_number": 2},
        ],
        embeddings=vectors,
    )

    assert added == 2
    assert store.count() == 2


def test_search_returns_most_similar_chunk(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_search",
    )

    vectors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    store.add_chunks(
        ids=["ml", "db"],
        documents=["Machine learning and neural networks", "Relational database systems"],
        metadatas=[{"source": "ml.md"}, {"source": "db.md"}],
        embeddings=vectors,
    )

    results = store.search(
        np.array([0.99, 0.01, 0.0], dtype=np.float32),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "ml"
    assert results[0]["text"] == "Machine learning and neural networks"
    assert "similarity" in results[0]


def test_search_empty_collection_returns_empty_list(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "empty"),
        collection_name="empty_chunks",
    )

    results = store.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        top_k=5,
    )

    assert results == []


def test_rejects_mismatched_input_lengths(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "invalid"),
        collection_name="invalid_chunks",
    )

    with pytest.raises(ValueError):
        store.add_chunks(
            ids=["one"],
            documents=["One document"],
            metadatas=[],
            embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        )


def test_rejects_invalid_top_k(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "topk"),
        collection_name="topk_chunks",
    )

    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=0)
