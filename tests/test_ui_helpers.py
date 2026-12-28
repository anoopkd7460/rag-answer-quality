from src.ui.presentation import prepare_sources


def test_prepare_sources_formats_filename_and_page():
    sources = [
        {
            "source": "machine_learning.md",
            "page_number": 2,
            "similarity": 0.8765,
            "chunk_id": "abc123",
        }
    ]

    result = prepare_sources(sources)

    assert result[0]["label"] == "machine_learning.md — Page 2"
    assert result[0]["similarity"] == "87.7%"
    assert result[0]["chunk_id"] == "abc123"


def test_prepare_sources_handles_missing_metadata():
    result = prepare_sources([{}])

    assert result[0]["label"] == "Unknown source"
    assert result[0]["similarity"] == "Not available"


def test_prepare_sources_handles_empty_sources():
    assert prepare_sources([]) == []
    assert prepare_sources(None) == []
