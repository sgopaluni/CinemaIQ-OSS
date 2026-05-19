"""Retrieval-only metrics (no LLM needed).

We score the retrieval service's hit lists against the golden's
``expected_movie_ids``:

- **recall@k** — fraction of expected movies recovered in top-k hits.
- **MRR**       — mean reciprocal rank of the first correct movie.
- **hit@k**     — binary: did *any* expected movie appear in top-k?

These run without the LLM, so we always have a signal even before EC2 Spot
vLLM is up.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalScore:
    recall_at_k: float
    mrr: float
    hit_at_k: float


def score_retrieval(
    expected_movie_ids: list[str],
    hit_movie_ids_in_rank_order: list[str],
    *,
    k: int = 5,
) -> RetrievalScore:
    """Compute per-question retrieval metrics.

    Args:
        expected_movie_ids: Gold movie ids. Empty list (out-of-scope question)
            yields a no-op score where any retrieval is neither right nor wrong.
        hit_movie_ids_in_rank_order: Distinct movie ids in the order they appear
            in the retrieval response. Duplicate ids from multiple chunks must
            be de-duped by the caller.
        k: Cutoff.
    """
    if not expected_movie_ids:
        # Out-of-scope: ideally the system returns nothing. Treat any hit as
        # a soft miss but don't divide by zero on recall.
        empty_is_correct = 1.0 if not hit_movie_ids_in_rank_order[:k] else 0.0
        return RetrievalScore(
            recall_at_k=empty_is_correct, mrr=empty_is_correct, hit_at_k=empty_is_correct
        )

    expected = set(expected_movie_ids)
    top_k = hit_movie_ids_in_rank_order[:k]
    hits_in_top_k = expected & set(top_k)
    recall = len(hits_in_top_k) / len(expected)
    hit = 1.0 if hits_in_top_k else 0.0

    mrr = 0.0
    for rank, mid in enumerate(top_k, start=1):
        if mid in expected:
            mrr = 1.0 / rank
            break

    return RetrievalScore(recall_at_k=recall, mrr=mrr, hit_at_k=hit)


def aggregate(scores: list[RetrievalScore]) -> RetrievalScore:
    """Mean across questions."""
    if not scores:
        return RetrievalScore(0.0, 0.0, 0.0)
    n = len(scores)
    return RetrievalScore(
        recall_at_k=sum(s.recall_at_k for s in scores) / n,
        mrr=sum(s.mrr for s in scores) / n,
        hit_at_k=sum(s.hit_at_k for s in scores) / n,
    )
