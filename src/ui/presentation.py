from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def format_similarity(similarity):
    """Format similarity using conventional half-up rounding."""
    if similarity is None:
        return "Not available"

    try:
        score = Decimal(str(similarity))
    except (InvalidOperation, TypeError, ValueError):
        return "Not available"

    if not score.is_finite():
        return "Not available"

    percentage = (score * Decimal("100")).quantize(
        Decimal("0.1"),
        rounding=ROUND_HALF_UP,
    )
    return f"{percentage:.1f}%"


def format_source(source):
    """Create a readable source label."""
    name = source.get("source") or "Unknown source"
    page = source.get("page_number")

    if page is not None:
        return f"{name} — Page {page}"

    return name


def prepare_sources(sources):
    """Prepare source metadata for the Streamlit interface."""
    prepared = []

    for source in sources or []:
        prepared.append({
            "label": format_source(source),
            "similarity": format_similarity(source.get("similarity")),
            "chunk_id": source.get("chunk_id"),
        })

    return prepared
