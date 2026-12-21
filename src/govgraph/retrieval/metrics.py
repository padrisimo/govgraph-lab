"""Retrieval metrics: recall@k, MRR and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations


def recall_at_k(expected: set[int], retrieved: list[int], k: int) -> float:
    """Fraction of expected articles that appear in the top-k retrieved ones."""
    if not expected:
        return 0.0
    return len(expected & set(retrieved[:k])) / len(expected)


def reciprocal_rank(expected: set[int], retrieved: list[int]) -> float:
    """1/rank of the first relevant hit; 0.0 if none was retrieved."""
    for rank, article in enumerate(retrieved, start=1):
        if article in expected:
            return 1.0 / rank
    return 0.0


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Fuse ranked id lists by RRF: score(d) = sum 1/(k + rank(d)), best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)
