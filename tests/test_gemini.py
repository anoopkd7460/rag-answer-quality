from types import SimpleNamespace

import pytest

from src.generation.gemini_generator import (
    GeminiGenerator,
    GeminiGenerationError,
)
from src.generation.rag_service import RAGService


class MockGeminiClient:
    def __init__(self, response_text="Generated test answer."):
        self.response_text = response_text
        self.models = self
        self.last_prompt = None
        self.last_model = None

    def generate_content(self, model, contents):
        self.last_model = model
        self.last_prompt = contents
        return SimpleNamespace(text=self.response_text)


def sample_chunks():
    return [
        {
            "chunk_id": "chunk-1",
            "text": "Machine learning enables systems to learn from data.",
            "metadata": {
                "source": "01_introduction_to_machine_learning.md",
                "page_number": 1,
            },
            "similarity": 0.85,
        }
    ]


def test_generator_initialization_with_mock_client():
    client = MockGeminiClient()
    generator = GeminiGenerator(client=client, model_name="test-model")

    assert generator.client is client
    assert generator.model_name == "test-model"


def test_prompt_contains_question_and_context():
    prompt = GeminiGenerator.build_prompt(
        "What is machine learning?",
        sample_chunks(),
    )

    assert "What is machine learning?" in prompt
    assert "learn from data" in prompt
    assert "01_introduction_to_machine_learning.md" in prompt


def test_prompt_rejects_empty_question():
    with pytest.raises(ValueError):
        GeminiGenerator.build_prompt("", sample_chunks())


def test_generate_answer_returns_gemini_response():
    client = MockGeminiClient("Machine learning learns from data.")
    generator = GeminiGenerator(client=client, model_name="test-model")

    answer = generator.generate_answer(
        "What is machine learning?",
        sample_chunks(),
    )

    assert answer == "Machine learning learns from data."
    assert client.last_model == "test-model"


def test_empty_context_does_not_call_gemini():
    client = MockGeminiClient()
    generator = GeminiGenerator(client=client)

    answer = generator.generate_answer("What is AI?", [])

    assert "could not find relevant information" in answer
    assert client.last_prompt is None


def test_empty_gemini_response_raises_error():
    client = MockGeminiClient(" ")
    generator = GeminiGenerator(client=client)

    with pytest.raises(GeminiGenerationError):
        generator.generate_answer("What is AI?", sample_chunks())


def test_gemini_api_error_is_wrapped():
    class FailingClient:
        class Models:
            @staticmethod
            def generate_content(model, contents):
                raise RuntimeError("Simulated API failure")

        models = Models()

    generator = GeminiGenerator(client=FailingClient())

    with pytest.raises(GeminiGenerationError):
        generator.generate_answer("What is AI?", sample_chunks())


def test_rag_service_integrates_retrieval_and_generation():
    class FakeRetrievalEngine:
        def retrieve(self, query, top_k=5):
            assert query == "What is machine learning?"
            assert top_k == 5
            return sample_chunks()

    class FakeGenerator:
        def generate_answer(self, question, retrieved_chunks):
            assert len(retrieved_chunks) == 1
            return "Machine learning learns from data."

    service = RAGService(
        retrieval_engine=FakeRetrievalEngine(),
        generator=FakeGenerator(),
        top_k=5,
    )

    result = service.ask("What is machine learning?")

    assert result["answer"] == "Machine learning learns from data."
    assert result["retrieved_chunks"] == 1
    assert result["sources"][0]["source"] == (
        "01_introduction_to_machine_learning.md"
    )


def test_rag_service_rejects_empty_question():
    service = RAGService(
        retrieval_engine=object(),
        generator=object(),
    )

    with pytest.raises(ValueError):
        service.ask("")


def test_rag_service_handles_empty_retrieval():
    class EmptyRetrievalEngine:
        def retrieve(self, query, top_k=5):
            return []

    class FakeGenerator:
        def generate_answer(self, question, retrieved_chunks):
            return "No relevant information found."

    service = RAGService(
        retrieval_engine=EmptyRetrievalEngine(),
        generator=FakeGenerator(),
    )

    result = service.ask("Explain an unknown topic.")

    assert result["retrieved_chunks"] == 0
    assert result["sources"] == []
    assert result["answer"] == "No relevant information found."


def test_rag_service_preserves_sources_when_generation_fails():
    class FakeRetrievalEngine:
        def retrieve(self, query, top_k=5):
            return sample_chunks()

    class FailingGenerator:
        def generate_answer(self, question, retrieved_chunks):
            raise GeminiGenerationError("Gemini timed out (504).")

    service = RAGService(
        retrieval_engine=FakeRetrievalEngine(),
        generator=FailingGenerator(),
    )

    result = service.ask("What is machine learning?")

    assert result["generation_status"] == "error"
    assert result["answer"] is None
    assert result["error"] == "Gemini timed out (504)."
    assert result["retrieved_chunks"] == 1
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == (
        "01_introduction_to_machine_learning.md"
    )


def test_rag_service_returns_success_status():
    class FakeRetrievalEngine:
        def retrieve(self, query, top_k=5):
            return sample_chunks()

    class FakeGenerator:
        def generate_answer(self, question, retrieved_chunks):
            return "Machine learning learns from data."

    service = RAGService(
        retrieval_engine=FakeRetrievalEngine(),
        generator=FakeGenerator(),
    )

    result = service.ask("What is machine learning?")

    assert result["generation_status"] == "success"
    assert result["answer"] == "Machine learning learns from data."
    assert result["error"] is None


def test_gemini_504_error_has_clear_message():
    class FailingClient:
        class Models:
            @staticmethod
            def generate_content(model, contents):
                raise RuntimeError("504 DEADLINE_EXCEEDED")

        models = Models()

    generator = GeminiGenerator(client=FailingClient())

    with pytest.raises(
        GeminiGenerationError,
        match="timed out",
    ):
        generator.generate_answer("What is AI?", sample_chunks())
