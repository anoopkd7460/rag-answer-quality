import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_retrieval
from src.evaluation.quality_evaluator import QualityEvaluator
from src.generation.gemini_generator import GeminiGenerator
from src.retrieval.retrieval_engine import RetrievalEngine


BENCHMARK_PATH = ROOT / "data" / "evaluation" / "benchmark.json"
REPORT_DIR = ROOT / "reports" / "evaluation"


def load_benchmark():
    with BENCHMARK_PATH.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError("Benchmark must contain at least one question.")

    ids = set()
    for item in data:
        for field in ("id", "question", "reference_answer", "relevant_sources"):
            if field not in item:
                raise ValueError(f"Benchmark item is missing: {field}")

        if item["id"] in ids:
            raise ValueError(f"Duplicate benchmark ID: {item['id']}")
        ids.add(item["id"])

        if not item["relevant_sources"]:
            raise ValueError(f"{item['id']} has no relevant sources.")

    return data


def source_names(chunks):
    names = []
    seen = set()

    for chunk in chunks:
        source = chunk.get("metadata", {}).get("source")
        if source and source not in seen:
            seen.add(source)
            names.append(source)

    return names


def average(values):
    return sum(values) / len(values) if values else None


def save_reports(results, summary, top_k):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"evaluation_{timestamp}.json"
    csv_path = REPORT_DIR / f"evaluation_{timestamp}.csv"

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": str(BENCHMARK_PATH.relative_to(ROOT)),
        "question_count": len(results),
        "top_k": top_k,
        "summary": summary,
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    fields = [
        "id",
        "category",
        "question",
        "retrieved_sources",
        "hit_rate",
        "precision",
        "reciprocal_rank",
        "generation_status",
        "judge_status",
        "generated_answer",
        "faithfulness_score",
        "correctness_score",
        "faithfulness_reason",
        "correctness_reason",
        "generation_error",
        "judge_error",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval and answer quality."
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    benchmark = load_benchmark()

    print("=" * 70)
    print("RAG ANSWER QUALITY EVALUATION")
    print("=" * 70)
    print(f"Benchmark questions: {len(benchmark)}")
    print(f"Retrieval top-k: {args.top_k}")
    print(f"LLM evaluation: {'Disabled' if args.retrieval_only else 'Enabled'}")

    engine = RetrievalEngine(
        persist_directory=str(ROOT / "data" / "vector_db")
    )

    generator = None
    judge = None

    if not args.retrieval_only:
        generator = GeminiGenerator()
        judge = QualityEvaluator(generator)

    results = []

    for index, item in enumerate(benchmark, start=1):
        print(f"\n[{index}/{len(benchmark)}] {item['id']}: {item['question']}")

        result = {
            "id": item["id"],
            "category": item.get("category", "uncategorized"),
            "question": item["question"],
            "retrieved_sources": [],
            "hit_rate": None,
            "precision": None,
            "reciprocal_rank": None,
            "generation_status": "skipped" if args.retrieval_only else "error",
            "judge_status": "skipped",
            "generated_answer": None,
            "faithfulness_score": None,
            "correctness_score": None,
            "faithfulness_reason": None,
            "correctness_reason": None,
            "generation_error": None,
            "judge_error": None,
        }

        try:
            chunks = engine.retrieve(item["question"], top_k=args.top_k)
            sources = source_names(chunks)

            metrics = evaluate_retrieval(
                sources,
                item["relevant_sources"],
                k=args.top_k,
            )

            result["retrieved_sources"] = sources
            result["hit_rate"] = metrics[f"hit_rate@{args.top_k}"]
            result["precision"] = metrics[f"precision@{args.top_k}"]
            result["reciprocal_rank"] = metrics["reciprocal_rank"]

            print(f"  Hit Rate@{args.top_k}: {result['hit_rate']:.2f}")
            print(f"  Precision@{args.top_k}: {result['precision']:.2f}")
            print(f"  Reciprocal Rank: {result['reciprocal_rank']:.2f}")

        except Exception as exc:
            result["generation_status"] = (
                "skipped" if args.retrieval_only else "error"
            )
            result["generation_error"] = (
                f"Retrieval failed: {type(exc).__name__}: {exc}"
            )
            print(f"  Retrieval error: {exc}")
            results.append(result)
            continue

        if args.retrieval_only:
            results.append(result)
            continue

        if not chunks:
            result["generation_status"] = "skipped"
            result["judge_status"] = "skipped"
            result["generation_error"] = "No retrieved context."
            results.append(result)
            continue

        # Generation and judging have independent failure handling.
        try:
            answer = generator.generate_answer(item["question"], chunks)
            result["generated_answer"] = answer
            result["generation_status"] = "success"
            print("  Generation: SUCCESS")

        except Exception as exc:
            result["generation_status"] = "error"
            result["generation_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            print(f"  Generation error: {exc}")
            results.append(result)
            continue

        try:
            quality = judge.evaluate(
                question=item["question"],
                reference_answer=item["reference_answer"],
                generated_answer=answer,
                retrieved_chunks=chunks,
            )

            result["judge_status"] = "success"
            result["faithfulness_score"] = quality["faithfulness_score"]
            result["correctness_score"] = quality["correctness_score"]
            result["faithfulness_reason"] = quality["faithfulness_reason"]
            result["correctness_reason"] = quality["correctness_reason"]

            print(f"  Faithfulness: {quality['faithfulness_score']:.2f}/5")
            print(f"  Correctness: {quality['correctness_score']:.2f}/5")

        except Exception as exc:
            result["judge_status"] = "error"
            result["judge_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  Judge error: {exc}")

        results.append(result)

    retrieval_results = [
        result for result in results
        if result["hit_rate"] is not None
    ]

    judged_results = [
        result for result in results
        if result["judge_status"] == "success"
    ]

    generated_results = [
        result for result in results
        if result["generation_status"] == "success"
    ]

    retrieval_summary = {
        "evaluated_questions": len(retrieval_results),
        f"hit_rate_at_{args.top_k}": average([
            result["hit_rate"] for result in retrieval_results
        ]),
        f"precision_at_{args.top_k}": average([
            result["precision"] for result in retrieval_results
        ]),
        "mrr": average([
            result["reciprocal_rank"] for result in retrieval_results
        ]),
    }

    summary = {
        "retrieval": retrieval_summary,
        "generation": {
            "successful": len(generated_results),
            "failed": sum(
                result["generation_status"] == "error" for result in results
            ),
        },
        "quality": {
            "judged_questions": len(judged_results),
            "judge_failures": sum(
                result["judge_status"] == "error" for result in results
            ),
            "faithfulness_average": average([
                result["faithfulness_score"] for result in judged_results
            ]),
            "correctness_average": average([
                result["correctness_score"] for result in judged_results
            ]),
        },
    }

    json_path, csv_path = save_reports(results, summary, args.top_k)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Retrieval questions evaluated: {len(retrieval_results)}/{len(results)}")
    print(f"Hit Rate@{args.top_k}: {retrieval_summary[f'hit_rate_at_{args.top_k}']:.2%}")
    print(f"Precision@{args.top_k}: {retrieval_summary[f'precision_at_{args.top_k}']:.2%}")
    print(f"MRR: {retrieval_summary['mrr']:.4f}")

    if not args.retrieval_only:
        print(f"Successful generations: {len(generated_results)}")
        print(f"Successful judge evaluations: {len(judged_results)}")
        print(f"Judge failures: {summary['quality']['judge_failures']}")

        faithfulness = summary["quality"]["faithfulness_average"]
        correctness = summary["quality"]["correctness_average"]

        print(
            "Average Faithfulness: "
            f"{faithfulness:.2f}/5" if faithfulness is not None
            else "Average Faithfulness: N/A"
        )
        print(
            "Average Correctness: "
            f"{correctness:.2f}/5" if correctness is not None
            else "Average Correctness: N/A"
        )

    print(f"\nJSON report: {json_path}")
    print(f"CSV report: {csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
