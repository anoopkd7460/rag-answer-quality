import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


class GeminiGenerationError(RuntimeError):
    """Raised when Gemini cannot generate an answer."""


class GeminiGenerator:
    """Generate grounded answers using the Gemini API."""

    def __init__(self, client=None, model_name=None):
        load_dotenv()

        self.model_name = model_name or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite",
        )

        if client is not None:
            self.client = client
        else:
            api_key = os.getenv("GEMINI_API_KEY")

            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY not found. Configure it in .env."
                )

            http_options = types.HttpOptions(
                timeout=30000,
                retry_options=types.HttpRetryOptions(attempts=1),
            )

            self.client = genai.Client(
                api_key=api_key,
                http_options=http_options,
            )

    @staticmethod
    def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page_number")

            source_label = f"[{source}"
            if page is not None:
                source_label += f", page {page}"
            source_label += "]"

            context_parts.append(
                f"Context {index} - {source_label}\\n"
                f"{chunk.get('text', '')}"
            )

        context = "\\n\\n".join(context_parts)

        return f"""
You are a professional AI/ML tutor and RAG assistant.

Answer using ONLY the supplied context.

FORMATTING INSTRUCTIONS:

1. For comparison questions:
   - Start with a relevant Markdown heading.
   - Use a Markdown comparison table.
   - Include 3-5 meaningful comparison aspects.
   - Add a short example when supported by context.
   - Avoid long paragraphs.

2. For explanation questions:
   - Start with a clear heading.
   - Give a direct definition.
   - Use short bullet points for key concepts.
   - Include relevant examples when supported.

3. For definition questions:
   - Give the definition first.
   - Briefly explain characteristics and uses.

4. General rules:
   - Use simple, professional English.
   - Prefer 60-120 words.
   - Never start with "Based on the provided context".
   - Avoid unnecessary introductions and conclusions.
   - Avoid repeated information and citations.
   - Cite relevant filenames naturally using [filename.md].
   - Never invent facts, sources, statistics or examples.
   - Clearly state when context is insufficient.
   - Respond naturally to greetings.
   - Politely handle unrelated questions.

The answer must be clean, readable Markdown.
Do not list all retrieved documents or mention context numbers.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

FORMATTED ANSWER:
""".strip()

    def generate_answer(
        self, question: str, retrieved_chunks: list[dict]
    ) -> str:
        if not retrieved_chunks:
            return (
                "I could not find relevant information in the knowledge "
                "base to answer this question."
            )

        prompt = self.build_prompt(question, retrieved_chunks)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )

            answer = getattr(response, "text", None)

            if not answer or not answer.strip():
                raise GeminiGenerationError(
                    "Gemini returned an empty response."
                )

            return answer.strip()

        except GeminiGenerationError:
            raise

        except Exception as exc:
            message = str(exc)
            normalized = message.upper()

            if "503" in message or "UNAVAILABLE" in normalized:
                user_message = (
                    "Gemini is temporarily unavailable (503). "
                    "Please retry later."
                )
            elif "504" in message or "DEADLINE_EXCEEDED" in normalized:
                user_message = (
                    "Gemini generation timed out (504). "
                    "Please retry later."
                )
            elif "429" in message or "RESOURCE_EXHAUSTED" in normalized:
                user_message = (
                    "Gemini API rate limit or quota exceeded (429). "
                    "Please check your API quota and retry later."
                )
            elif "401" in message or "403" in message or "PERMISSION_DENIED" in normalized:
                user_message = (
                    "Gemini API authentication or permission failed. "
                    "Check your API key and model access."
                )
            else:
                user_message = (
                    f"Gemini answer generation failed: {message}"
                )

            raise GeminiGenerationError(user_message) from exc
