import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.rag_service import RAGService


def main():
    service = RAGService(
        top_k=5,
    )

    questions = [
        "What is machine learning and how does it work?",
        "Explain the difference between classification and regression.",
        "What are precision, recall and F1 score?",
    ]

    print("=" * 70)
    print("PHASE 4: END-TO-END RAG VALIDATION")
    print("=" * 70)

    for index, question in enumerate(questions, start=1):
        print(f"\nQUESTION {index}: {question}")
        print("-" * 70)

        result = service.ask(question)

        print("\nGENERATED ANSWER:")
        print(result["answer"])

        print("\nRETRIEVED CHUNKS:", result["retrieved_chunks"])
        print("SOURCE DOCUMENTS:")

        for source in result["sources"]:
            print(
                f"- {source['source']} "
                f"(similarity: {source['similarity']})"
            )

        print("\n" + "-" * 70)

    print("\nEND-TO-END RAG VALIDATION: COMPLETED")


if __name__ == "__main__":
    main()
