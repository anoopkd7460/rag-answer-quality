from src.generation.gemini_generator import (
    GeminiGenerator,
    GeminiGenerationError,
)
from src.retrieval.retrieval_engine import RetrievalEngine


class RAGService:
    """Coordinate retrieval and grounded answer generation."""

    def __init__(
        self,
        retrieval_engine=None,
        generator=None,
        top_k=5,
    ):
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.retrieval_engine = retrieval_engine or RetrievalEngine()
        self.generator = generator or GeminiGenerator()
        self.top_k = top_k

    def ask(self, question: str) -> dict:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        clean_question = question.strip()

        retrieved_chunks = self.retrieval_engine.retrieve(
            clean_question,
            top_k=self.top_k,
        )

        # Build sources before generation so they survive API failures.
        sources = []
        seen_sources = set()

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "Unknown source")

            if source not in seen_sources:
                seen_sources.add(source)
                sources.append({
                    "source": source,
                    "page_number": metadata.get("page_number"),
                    "similarity": chunk.get("similarity"),
                    "chunk_id": chunk.get("chunk_id"),
                })

        try:
            answer = self.generator.generate_answer(
                clean_question,
                retrieved_chunks,
            )

            return {
                "question": clean_question,
                "answer": answer,
                "sources": sources,
                "retrieved_chunks": len(retrieved_chunks),
                "generation_status": "success",
                "error": None,
            }

        except GeminiGenerationError as exc:
            return {
                "question": clean_question,
                "answer": None,
                "sources": sources,
                "retrieved_chunks": len(retrieved_chunks),
                "generation_status": "error",
                "error": str(exc),
            }
