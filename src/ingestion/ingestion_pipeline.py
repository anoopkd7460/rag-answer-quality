
import json
from pathlib import Path
from collections import Counter

from src.ingestion.document_loader import load_directory
from src.ingestion.chunking import TextChunker


DOCUMENT_DIR = Path("data/documents")
OUTPUT_DIR = Path("data/processed")

CHUNK_OUTPUT = OUTPUT_DIR / "chunks.jsonl"
REPORT_OUTPUT = OUTPUT_DIR / "ingestion_report.json"


def run_ingestion():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting document ingestion...")

    documents = load_directory(DOCUMENT_DIR)

    if not documents:
        raise ValueError("No readable documents found.")

    print(f"Loaded document records: {len(documents)}")

    chunker = TextChunker(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = chunker.chunk_documents(documents)

    if not chunks:
        raise ValueError("No chunks were generated.")

    with CHUNK_OUTPUT.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    sources = set(doc["source_path"] for doc in documents)

    report = {
        "total_source_files": len(sources),
        "total_document_records": len(documents),
        "total_chunks": len(chunks),
        "chunk_size": 500,
        "chunk_overlap": 100,
        "categories": dict(
            Counter(doc["category"] for doc in documents)
        ),
        "file_types": dict(
            Counter(doc["file_type"] for doc in documents)
        ),
        "output_file": str(CHUNK_OUTPUT)
    }

    with REPORT_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nINGESTION REPORT")
    print("=" * 40)
    print("Source files:", report["total_source_files"])
    print("Document records:", report["total_document_records"])
    print("Generated chunks:", report["total_chunks"])
    print("Chunk size:", report["chunk_size"])
    print("Chunk overlap:", report["chunk_overlap"])
    print("Output:", CHUNK_OUTPUT)
    print("Report:", REPORT_OUTPUT)

    print("\nINGESTION STATUS: SUCCESS")

    return report


if __name__ == "__main__":
    run_ingestion()
