from collections.abc import Iterable


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")


def _normalize_sources(sources: Iterable[str]) -> list[str]:
    if sources is None:
        raise ValueError("Sources cannot be None.")

    normalized = []
    seen = set()

    for source in sources:
        if not isinstance(source, str) or not source.strip():
            continue

        clean_source = source.strip()
        if clean_source not in seen:
            seen.add(clean_source)
            normalized.append(clean_source)

    return normalized


def hit_rate_at_k(
    retrieved_sources: Iterable[str],
    relevant_sources: Iterable[str],
    k: int = 5,
) -> float:
    """Return 1.0 if any relevant source appears in the top-k results."""
    _validate_k(k)
    retrieved = _normalize_sources(retrieved_sources)[:k]
    relevant = set(_normalize_sources(relevant_sources))

    if not relevant:
        raise ValueError("At least one relevant source is required.")

    return float(any(source in relevant for source in retrieved))


def precision_at_k(
    retrieved_sources: Iterable[str],
    relevant_sources: Iterable[str],
    k: int = 5,
) -> float:
    """Calculate document-level precision over the top-k unique sources."""
    _validate_k(k)
    retrieved = _normalize_sources(retrieved_sources)[:k]
    relevant = set(_normalize_sources(relevant_sources))

    if not relevant:
        raise ValueError("At least one relevant source is required.")

    relevant_retrieved = sum(source in relevant for source in retrieved)
    return relevant_retrieved / k


def reciprocal_rank(
    retrieved_sources: Iterable[str],
    relevant_sources: Iterable[str],
) -> float:
    """Return the reciprocal rank of the first relevant retrieved source."""
    retrieved = _normalize_sources(retrieved_sources)
    relevant = set(_normalize_sources(relevant_sources))

    if not relevant:
        raise ValueError("At least one relevant source is required.")

    for rank, source in enumerate(retrieved, start=1):
        if source in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    retrieval_runs: Iterable[tuple[Iterable[str], Iterable[str]]],
) -> float:
    """Calculate mean reciprocal rank across multiple queries."""
    runs = list(retrieval_runs)

    if not runs:
        raise ValueError("At least one retrieval run is required.")

    scores = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in runs
    ]
    return sum(scores) / len(scores)


def evaluate_retrieval(
    retrieved_sources: Iterable[str],
    relevant_sources: Iterable[str],
    k: int = 5,
) -> dict:
    """Calculate retrieval metrics for one benchmark question."""
    retrieved = _normalize_sources(retrieved_sources)
    relevant = _normalize_sources(relevant_sources)

    return {
        f"hit_rate@{k}": hit_rate_at_k(retrieved, relevant, k),
        f"precision@{k}": precision_at_k(retrieved, relevant, k),
        "reciprocal_rank": reciprocal_rank(retrieved, relevant),
    }
