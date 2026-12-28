import json
from pathlib import Path

CHUNK_FILE = Path("data/processed/chunks.jsonl")
REPORT_FILE = Path("data/processed/ingestion_report.json")


def verify():
    assert CHUNK_FILE.exists(), "chunks.jsonl missing"
    assert REPORT_FILE.exists(), "ingestion_report.json missing"

    chunks = []

    with CHUNK_FILE.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    with REPORT_FILE.open(encoding="utf-8") as file:
        report = json.load(file)

    assert chunks, "No chunks found"

    required_fields = {
        "chunk_id",
        "text",
        "source",
        "source_path",
        "category",
        "file_type",
        "chunk_index",
        "token_count"
    }

    for chunk in chunks:
        missing = required_fields - set(chunk)
        assert not missing, f"Missing fields: {missing}"
        assert chunk["text"].strip(), "Empty chunk found"

    ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"
    assert report["total_chunks"] == len(chunks)
    assert report["total_source_files"] == 22

    print("\nPHASE 2 VERIFICATION")
    print("=" * 40)
    print("Source files:", report["total_source_files"])
    print("Chunks:", len(chunks))
    print("Unique IDs:", len(set(ids)))
    print("Metadata: VALID")
    print("Report: VALID")
    print("\nPHASE 2 STATUS: PASSED")


if __name__ == "__main__":
    verify()
