
from pathlib import Path
import re
import pymupdf


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def clean_text(text: str) -> str:
    """Normalize extracted document text."""

    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_pdf(file_path: Path) -> list[dict]:
    """Extract text page by page from a PDF."""

    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))

            if text:
                documents.append({
                    "text": text,
                    "source": file_path.name,
                    "source_path": str(file_path),
                    "page_number": page_number,
                    "category": file_path.parent.name,
                    "file_type": "pdf"
                })

    return documents


def load_text_file(file_path: Path) -> list[dict]:
    """Load Markdown or TXT documents."""

    text = file_path.read_text(encoding="utf-8-sig")
    text = clean_text(text)

    if not text:
        return []

    return [{
        "text": text,
        "source": file_path.name,
        "source_path": str(file_path),
        "page_number": None,
        "category": file_path.parent.name,
        "file_type": file_path.suffix.lower().replace(".", "")
    }]


def load_document(file_path: Path) -> list[dict]:
    """Load a supported document."""

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    if extension == ".pdf":
        return load_pdf(file_path)

    return load_text_file(file_path)


def load_directory(directory: str | Path) -> list[dict]:
    """Load all supported documents recursively."""

    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    documents = []

    for file_path in sorted(directory.rglob("*")):
        if file_path.is_file():
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                documents.extend(load_document(file_path))

    return documents

