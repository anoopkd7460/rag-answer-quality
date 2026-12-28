import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.retrieval_engine import RetrievalEngine


def main():
    engine = RetrievalEngine(
        persist_directory=str(ROOT / "data" / "vector_db")
    )

    benchmark = [
        {
            "question": "What is machine learning and how does it work?",
            "expected_source": "01_introduction_to_machine_learning.md",
        },
        {
            "question": "Explain supervised learning and classification algorithms.",
            "expected_source": "04_supervised_learning_fundamentals.md",
        },
        {
            "question": "What is the difference between classification and regression?",
            "expected_source": "04_supervised_learning_fundamentals.md",
        },
        {
            "question": "Explain neural networks and deep learning.",
            "expected_source": "15_deep_learning_fundamentals.md",
        },
        {
            "question": "What are precision, recall and F1 score?",
            "expected_source": "17_model_evaluation_metrics.md",
        },
    ]

    rank1_hits = 0
    reciprocal_rank_total = 0

    print("=" * 65)
    print("RETRIEVAL QUALITY BENCHMARK")
    print("=" * 65)

    for item in benchmark:
        results = engine.retrieve(item["question"], top_k=5)
        expected = item["expected_source"]

        ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if result["metadata"].get("source") == expected
        ]

        reciprocal_rank = 1 / ranks[0] if ranks else 0
        reciprocal_rank_total += reciprocal_rank

        if ranks and ranks[0] == 1:
            rank1_hits += 1

        print(f"\nQuestion: {item['question']}")
        print(f"Expected: {expected}")
        print(f"Actual rank: {ranks[0] if ranks else 'NOT FOUND'}")
        print(f"Reciprocal rank: {reciprocal_rank:.3f}")

    total = len(benchmark)
    hit_rate = rank1_hits / total
    mrr = reciprocal_rank_total / total

    print("\n" + "=" * 65)
    print(f"Rank-1 hits: {rank1_hits}/{total}")
    print(f"Hit Rate @ 1: {hit_rate:.2%}")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
