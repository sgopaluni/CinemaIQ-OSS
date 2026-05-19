"""Loader + schema for the golden Q&A dataset.

The schema is versioned via the file name (golden-v1.jsonl); the loader is
schema-agnostic above v1 — add new optional fields here, drop nothing.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["factual", "multi_hop", "ambiguous", "out_of_scope", "idk_expected"]
Difficulty = Literal["easy", "medium", "hard"]


class GoldenItem(BaseModel):
    id: str
    question: str
    expected_answer: str
    expected_movie_ids: list[str] = Field(default_factory=list)
    category: Category
    difficulty: Difficulty


def load_golden(path: Path) -> Iterator[GoldenItem]:
    """Yield ``GoldenItem`` records from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"golden dataset not found: {path}")
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            yield GoldenItem.model_validate(json.loads(line))


def load_golden_list(path: Path) -> list[GoldenItem]:
    return list(load_golden(path))
