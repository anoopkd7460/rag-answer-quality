
from pathlib import Path
import csv
import re

DOCUMENT_DIR = Path("data/documents")
MANIFEST_PATH = Path("data/documents_manifest.csv")

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
MIN_DOCUMENTS = 20
MIN_WORDS = 100


def count_words(text):
    return len(re.findall(r"\b[\w'-]+\b", text))


def validate_dataset():
    documents = []

    for file_path in sorted(DOCUMENT_DIR.rglob("*")):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        category = file_path.parent.name

        if file_path.suffix.lower() == ".pdf":
            word_count = 0
            status = "pending_pdf_extraction"
        else:
            text = file_path.read_text(encoding="utf-8")
            word_count = count_words(text)

            status = (
                "valid"
                if word_count >= MIN_WORDS
                else "insufficient_content"
            )

        documents.append({
            "document_id": f"DOC{len(documents) + 1:03d}",
            "filename": file_path.name,
            "category": category,
            "file_type": file_path.suffix.lower().replace(".", ""),
            "word_count": word_count,
            "status": status
        })

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "document_id",
        "filename",
        "category",
        "file_type",
        "word_count",
        "status"
    ]

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(documents)

    valid = [d for d in documents if d["status"] == "valid"]
    failed = [d for d in documents if d["status"] != "valid"]

    print("\nDATASET VALIDATION REPORT")
    print("=" * 55)
    print(f"Total documents: {len(documents)}")
    print(f"Valid documents: {len(valid)}")
    print(f"Failed documents: {len(failed)}")
    print(f"Minimum required: {MIN_DOCUMENTS}")
    print(f"Minimum words per document: {MIN_WORDS}")

    if failed:
        print("\nDOCUMENTS NEEDING ATTENTION:")
        for doc in failed:
            print(
                f"- {doc['filename']}: "
                f"{doc['word_count']} words ({doc['status']})"
            )

    print("\nMANIFEST:", MANIFEST_PATH)

    if len(valid) >= MIN_DOCUMENTS:
        print("\nSTATUS: PASSED")
        return True

    print("\nSTATUS: FAILED")
    return False


if __name__ == "__main__":
    validate_dataset()
