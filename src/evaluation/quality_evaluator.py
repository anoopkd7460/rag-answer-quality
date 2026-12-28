import json

from google.genai import types


class QualityEvaluator:
    """Use Gemini as an LLM judge for RAG answer quality."""

    def __init__(self, generator):
        self.client = generator.client
        self.model_name = generator.model_name

    @staticmethod
    def _validate_result(result: dict) -> dict:
        required = {
            "faithfulness_score",
            "correctness_score",
            "faithfulness_reason",
            "correctness_reason",
        }

        if not isinstance(result, dict) or not required.issubset(result):
            raise ValueError("Gemini judge returned an incomplete evaluation.")

        validated = {}

        for field in ("faithfulness_score", "correctness_score"):
            score = result[field]
            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not 0 <= score <= 5
            ):
                raise ValueError(f"{field} must be a number between 0 and 5.")
            validated[field] = float(score)

        for field in ("faithfulness_reason", "correctness_reason"):
            value = result[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string.")
            validated[field] = value.strip()

        return validated

    def evaluate(
        self,
        question: str,
        reference_answer: str,
        generated_answer: str,
        retrieved_chunks: list[dict],
    ) -> dict:
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        if not reference_answer.strip():
            raise ValueError("Reference answer cannot be empty.")
        if not generated_answer.strip():
            raise ValueError("Generated answer cannot be empty.")
        if not retrieved_chunks:
            raise ValueError("Retrieved context cannot be empty.")

        context = "\n\n".join(
            f"Source: {chunk.get('metadata', {}).get('source', 'Unknown')}\n"
            f"{chunk.get('text', '')}"
            for chunk in retrieved_chunks
        )

        prompt = f"""
You are an independent evaluator assessing a Retrieval-Augmented
Generation system.

Evaluate the generated answer using the question, reference answer,
and retrieved context.

Scoring scale for both dimensions:
0 = Completely incorrect or unsupported.
1 = Mostly incorrect or unsupported.
2 = Partially correct, with major problems.
3 = Generally correct, with some omissions or minor issues.
4 = Very good, with only minor issues.
5 = Fully correct and well supported.

Faithfulness measures whether claims in the generated answer are
supported by the retrieved context.

Correctness measures whether the generated answer addresses the
question accurately and captures the important information in the
reference answer. Do not require identical wording.

Do not reward unsupported claims. Do not assume information that is
not present in the supplied material.

Return only valid JSON with exactly these fields:
{{
  "faithfulness_score": 0,
  "correctness_score": 0,
  "faithfulness_reason": "Short explanation",
  "correctness_reason": "Short explanation"
}}

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{generated_answer}
""".strip()

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )

        response_text = getattr(response, "text", None)
        if not response_text:
            raise ValueError("Gemini judge returned an empty response.")

        try:
            result = json.loads(response_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Gemini judge returned invalid JSON."
            ) from exc

        return self._validate_result(result)
