"""Unit tests for retrieval-only metrics (no LLM dependency)."""

from __future__ import annotations

import pytest

from cinemaiq.evals.retrieval_metrics import aggregate, score_retrieval


@pytest.mark.unit
def test_perfect_recall_and_top_rank() -> None:
    s = score_retrieval(["m1", "m2"], ["m1", "m2", "m3"], k=5)
    assert s.recall_at_k == 1.0
    assert s.mrr == 1.0
    assert s.hit_at_k == 1.0


@pytest.mark.unit
def test_partial_recall() -> None:
    s = score_retrieval(["m1", "m2"], ["m1", "x", "y"], k=5)
    assert s.recall_at_k == 0.5
    assert s.mrr == 1.0
    assert s.hit_at_k == 1.0


@pytest.mark.unit
def test_no_hits() -> None:
    s = score_retrieval(["m1"], ["x", "y"], k=5)
    assert s.recall_at_k == 0.0
    assert s.mrr == 0.0
    assert s.hit_at_k == 0.0


@pytest.mark.unit
def test_mrr_uses_first_match() -> None:
    s = score_retrieval(["m1"], ["x", "y", "m1"], k=5)
    assert s.mrr == 1 / 3


@pytest.mark.unit
def test_top_k_cutoff_respected() -> None:
    s = score_retrieval(["m1"], ["x", "y", "z", "m1"], k=3)
    assert s.recall_at_k == 0.0
    assert s.hit_at_k == 0.0


@pytest.mark.unit
def test_out_of_scope_rewards_empty_retrieval() -> None:
    s = score_retrieval([], [], k=5)
    assert s.recall_at_k == 1.0
    assert s.hit_at_k == 1.0


@pytest.mark.unit
def test_out_of_scope_penalises_hits() -> None:
    s = score_retrieval([], ["m1"], k=5)
    assert s.recall_at_k == 0.0
    assert s.hit_at_k == 0.0


@pytest.mark.unit
def test_aggregate_means_across_questions() -> None:
    scores = [
        score_retrieval(["m1"], ["m1"], k=5),  # 1.0
        score_retrieval(["m1"], ["x"], k=5),   # 0.0
    ]
    agg = aggregate(scores)
    assert agg.recall_at_k == 0.5
    assert agg.mrr == 0.5
    assert agg.hit_at_k == 0.5
