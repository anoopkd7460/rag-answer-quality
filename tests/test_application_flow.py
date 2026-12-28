from unittest.mock import MagicMock, patch

from src.generation.rag_service import RAGService


def test_rag_service_returns_grounded_answer():
    retrieval = MagicMock()
    generator = MagicMock()

    retrieval.retrieve.return_value = [
        {
            "text": "Supervised learning uses labelled data.",
            "metadata": {
                "source": "04_supervised_learning_fundamentals.md",
                "page_number": 1,
            },
            "similarity": 0.91,
            "chunk_id": "chunk-001",
        }
    ]

    generator.generate_answer.return_value = (
        "Supervised learning uses labelled data."
    )

    service = RAGService(
        retrieval_engine=retrieval,
        generator=generator,
        top_k=5,
    )

    result = service.ask("What is supervised learning?")

    assert result["generation_status"] == "success"
    assert result["answer"] is not None
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == (
        "04_supervised_learning_fundamentals.md"
    )


def test_rag_service_preserves_sources_on_generation_failure():
    from src.generation.gemini_generator import GeminiGenerationError

    retrieval = MagicMock()
    generator = MagicMock()

    retrieval.retrieve.return_value = [
        {
            "text": "Supervised learning uses labelled data.",
            "metadata": {
                "source": "04_supervised_learning_fundamentals.md",
                "page_number": 1,
            },
            "similarity": 0.91,
            "chunk_id": "chunk-001",
        }
    ]

    generator.generate_answer.side_effect = GeminiGenerationError(
        "Gemini temporarily unavailable."
    )

    service = RAGService(
        retrieval_engine=retrieval,
        generator=generator,
    )

    result = service.ask("What is supervised learning?")

    assert result["generation_status"] == "error"
    assert result["answer"] is None
    assert len(result["sources"]) == 1
    assert "temporarily unavailable" in result["error"]
