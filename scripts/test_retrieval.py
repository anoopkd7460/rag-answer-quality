import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.retrieval_engine import RetrievalEngine


def main():
    print("=" * 70)
    print("PHASE 3: SEMANTIC RETRIEVAL VALIDATION")
    print("=" * 70)

    engine = RetrievalEngine(
        persist_directory=str(PROJECT_ROOT / "data" / "vector_db")
    )

    questions = [
        "What is machine learning and how does it work?",
        "Explain supervised learning and classification algorithms.",
        "What is the difference between classification and regression?",
        "Explain neural networks and deep learning.",
        "What are precision, recall and F1 score?",
    ]

    total_passed = 0

    for index, question in enumerate(questions, start=1):
        print(f"\n{'-' * 70}")
        print(f"QUESTION {index}: {question}")
        print("-" * 70)

        results = engine.retrieve(question, top_k=5)

        if not results:
            print("FAIL: No documents retrieved.")
            continue

        print(f"Retrieved results: {len(results)}")

        for rank, result in enumerate(results, start=1):
            metadata = result["metadata"]
            source = metadata.get("source", "Unknown source")

            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Source: {source}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Text: {result['text'][:350]}...")

        if len(results) == 5:
            total_passed += 1
            print("\nQUERY STATUS: PASSED")
        else:
            print("\nQUERY STATUS: FAILED")

    print("\n" + "=" * 70)
    print(f"SUCCESSFUL QUERIES: {total_passed}/{len(questions)}")
    print(f"TOTAL DATABASE RECORDS: {engine.vector_store.count()}")

    if total_passed == len(questions):
        print("PHASE 3 SEMANTIC RETRIEVAL: PASSED")
    else:
        print("PHASE 3 SEMANTIC RETRIEVAL: NEEDS INVESTIGATION")

    print("=" * 70)


if __name__ == "__main__":
    main()
