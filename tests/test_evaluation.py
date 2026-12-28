import pytest

from src.evaluation.metrics import (
    evaluate_retrieval,
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    reciprocal_rank,
)


def test_hit_rate_at_k_finds_relevant_source():
    assert hit_rate_at_k(
        ["a.md", "b.md", "c.md"],
        ["b.md"],
        k=3,
    ) == 1.0


def test_hit_rate_at_k_returns_zero_when_missing():
    assert hit_rate_at_k(
        ["a.md", "b.md"],
        ["c.md"],
        k=2,
    ) == 0.0


def test_hit_rate_respects_k():
    assert hit_rate_at_k(
        ["a.md", "b.md", "c.md"],
        ["c.md"],
        k=2,
    ) == 0.0


def test_precision_at_k():
    assert precision_at_k(
        ["a.md", "b.md", "c.md", "d.md"],
        ["a.md", "c.md"],
        k=4,
    ) == 0.5


def test_precision_uses_k_as_denominator():
    assert precision_at_k(
        ["a.md"],
        ["a.md"],
        k=5,
    ) == 0.2


def test_reciprocal_rank():
    assert reciprocal_rank(
        ["a.md", "b.md", "c.md"],
        ["c.md"],
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_returns_zero_when_missing():
    assert reciprocal_rank(
        ["a.md", "b.md"],
        ["c.md"],
    ) == 0.0


def test_mean_reciprocal_rank():
    runs = [
        (["a.md", "b.md"], ["a.md"]),
        (["a.md", "b.md"], ["b.md"]),
    ]

    assert mean_reciprocal_rank(runs) == pytest.approx(0.75)


def test_duplicate_sources_are_counted_once():
    assert precision_at_k(
        ["a.md", "a.md", "b.md"],
        ["a.md"],
        k=3,
    ) == pytest.approx(1 / 3)


def test_evaluate_retrieval_returns_all_metrics():
    result = evaluate_retrieval(
        ["a.md", "b.md", "c.md"],
        ["b.md"],
        k=3,
    )

    assert result["hit_rate@3"] == 1.0
    assert result["precision@3"] == pytest.approx(1 / 3)
    assert result["reciprocal_rank"] == 0.5


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError):
        hit_rate_at_k(["a.md"], ["a.md"], k=k)


def test_empty_retrieval_returns_zero_scores():
    result = evaluate_retrieval([], ["a.md"], k=5)

    assert result["hit_rate@5"] == 0.0
    assert result["precision@5"] == 0.0
    assert result["reciprocal_rank"] == 0.0


def test_empty_retrieval_runs_are_rejected():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([])

from types import SimpleNamespace

from src.evaluation.quality_evaluator import QualityEvaluator


def test_quality_evaluator_parses_valid_json():
    class FakeModels:
        @staticmethod
        def generate_content(model, contents, config):
            return SimpleNamespace(
                text=(
                    '{"faithfulness_score": 4, '
                    '"correctness_score": 5, '
                    '"faithfulness_reason": "Supported by context.", '
                    '"correctness_reason": "Matches reference."}'
                )
            )

    generator = SimpleNamespace(
        client=SimpleNamespace(models=FakeModels()),
        model_name="test-model",
    )

    evaluator = QualityEvaluator(generator)
    result = evaluator.evaluate(
        question="What is machine learning?",
        reference_answer="It learns patterns from data.",
        generated_answer="It learns patterns from data.",
        retrieved_chunks=[
            {
                "text": "Machine learning learns patterns from data.",
                "metadata": {"source": "ml.md"},
            }
        ],
    )

    assert result["faithfulness_score"] == 4.0
    assert result["correctness_score"] == 5.0


def test_quality_evaluator_rejects_invalid_score():
    class FakeModels:
        @staticmethod
        def generate_content(model, contents, config):
            return SimpleNamespace(
                text=(
                    '{"faithfulness_score": 7, '
                    '"correctness_score": 5, '
                    '"faithfulness_reason": "Reason.", '
                    '"correctness_reason": "Reason."}'
                )
            )

    generator = SimpleNamespace(
        client=SimpleNamespace(models=FakeModels()),
        model_name="test-model",
    )

    evaluator = QualityEvaluator(generator)

    with pytest.raises(ValueError, match="between 0 and 5"):
        evaluator.evaluate(
            question="Question?",
            reference_answer="Reference.",
            generated_answer="Answer.",
            retrieved_chunks=[
                {"text": "Context.", "metadata": {"source": "test.md"}}
            ],
        )


def test_quality_evaluator_rejects_empty_context():
    generator = SimpleNamespace(
        client=object(),
        model_name="test-model",
    )
    evaluator = QualityEvaluator(generator)

    with pytest.raises(ValueError, match="context cannot be empty"):
        evaluator.evaluate(
            question="Question?",
            reference_answer="Reference.",
            generated_answer="Answer.",
            retrieved_chunks=[],
        )
