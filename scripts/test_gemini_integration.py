import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.gemini_generator import GeminiGenerator


def main():
    generator = GeminiGenerator()

    chunks = [
        {
            "chunk_id": "integration-test-1",
            "text": (
                "Retrieval-Augmented Generation combines information "
                "retrieval with text generation. Retrieved documents "
                "provide external context to a language model."
            ),
            "metadata": {
                "source": "rag_fundamentals.md",
                "page_number": 1,
            },
        }
    ]

    print("=" * 60)
    print("PHASE 4: GEMINI API INTEGRATION TEST")
    print("=" * 60)
    print("Model:", generator.model_name)

    answer = generator.generate_answer(
        "What is Retrieval-Augmented Generation?",
        chunks,
    )

    print("\nGENERATED ANSWER")
    print("-" * 60)
    print(answer)
    print("\nGEMINI INTEGRATION: SUCCESS")


if __name__ == "__main__":
    main()
