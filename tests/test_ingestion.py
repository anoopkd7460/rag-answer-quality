
from pathlib import Path

from src.ingestion.document_loader import (
    clean_text,
    load_text_file,
    load_directory
)


def test_clean_text():
    result = clean_text("Hello    world\n\n\nPython")

    assert result == "Hello world\n\nPython"


def test_load_markdown(tmp_path):
    file_path = tmp_path / "sample.md"
    file_path.write_text(
        "# Machine Learning\nThis is a test.",
        encoding="utf-8"
    )

    documents = load_text_file(file_path)

    assert len(documents) == 1
    assert "Machine Learning" in documents[0]["text"]


def test_load_empty_directory(tmp_path):
    documents = load_directory(tmp_path)

    assert documents == []


def test_load_directory_multiple_files(tmp_path):
    (tmp_path / "first.md").write_text("First document.", encoding="utf-8")
    (tmp_path / "second.txt").write_text("Second document.", encoding="utf-8")

    documents = load_directory(tmp_path)

    assert len(documents) == 2
