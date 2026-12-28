import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=60000,
        retry_options=types.HttpRetryOptions(attempts=1)
    )
)

models = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

for model_name in models:
    print(f"\nTesting model: {model_name}")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents="In one sentence, explain what Retrieval-Augmented Generation (RAG) is."
        )

        if response.text:
            print("STATUS: SUCCESS")
            print("MODEL:", model_name)
            print("RESPONSE:", response.text)
            break
        else:
            print("STATUS: EMPTY RESPONSE")

    except Exception as exc:
        print("STATUS: FAILED")
        print("ERROR TYPE:", type(exc).__name__)
        print("ERROR:", str(exc)[:1000])

else:
    print("\nBoth model generation tests failed.")

