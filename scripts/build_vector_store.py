import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

from src.embeddings.embedding_generator import EmbeddingGenerator
from src.retrieval.vector_store import ChromaVectorStore


CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
VECTOR_DB_DIR = PROJECT_ROOT / "data" / "vector_db"


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Chunk file not found: {path}")

    chunks = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            text = item.get("text")
            chunk_id = item.get("chunk_id") or item.get("id")

            if not chunk_id:
                raise ValueError(f"Missing chunk ID on line {line_number}.")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty text on line {line_number}.")

            chunks.append({
                "id": str(chunk_id),
                "text": text.strip(),
                "metadata": {
                    key: value
                    for key, value in item.items()
                    if key not in {"text", "chunk_id", "id"}
                },
            })

    if not chunks:
        raise ValueError("No usable chunks found.")

    if len({item["id"] for item in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs found in the input file.")

    return chunks


def main():
    print("=" * 60)
    print("PHASE 3: EMBEDDING AND VECTOR DATABASE BUILD")
    print("=" * 60)

    chunks = load_chunks(CHUNKS_FILE)
    print(f"Loaded chunks: {len(chunks)}")

    embedder = EmbeddingGenerator()
    embeddings = embedder.encode_documents(
        [item["text"] for item in chunks]
    )

    print(f"Embedding matrix shape: {embeddings.shape}")

    store = ChromaVectorStore(
        persist_directory=str(VECTOR_DB_DIR)
    )

    added = store.add_chunks(
        ids=[item["id"] for item in chunks],
        documents=[item["text"] for item in chunks],
        metadatas=[item["metadata"] for item in chunks],
        embeddings=embeddings,
    )

    print(f"Chunks upserted: {added}")
    print(f"Total records in ChromaDB: {store.count()}")
    print(f"Vector database: {VECTOR_DB_DIR}")
    print("\nPHASE 3 VECTOR DATABASE BUILD: SUCCESS")


if __name__ == "__main__":
    main()
