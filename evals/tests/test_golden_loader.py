"""Verify the committed golden dataset parses."""

from __future__ import annotations

from pathlib import Path

import pytest

from cinemaiq.evals.golden import load_golden_list

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "golden-v1.jsonl"


@pytest.mark.unit
def test_golden_file_parses() -> None:
    items = load_golden_list(GOLDEN)
    assert len(items) >= 10
    for it in items:
        assert it.id
        assert it.question
        assert it.expected_answer
        assert it.category in {"factual", "multi_hop", "ambiguous", "out_of_scope", "idk_expected"}
        assert it.difficulty in {"easy", "medium", "hard"}


@pytest.mark.unit
def test_golden_has_out_of_scope_case() -> None:
    items = load_golden_list(GOLDEN)
    oos = [it for it in items if it.category == "out_of_scope"]
    assert oos, "golden dataset should include at least one out-of-scope question"
    for it in oos:
        assert it.expected_movie_ids == [], "out-of-scope items must have no expected movies"
