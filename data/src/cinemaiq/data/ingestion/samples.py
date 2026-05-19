"""Load the committed sample dataset from ``data/samples/movies.jsonl``."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

from cinemaiq.core import Movie


def _samples_dir() -> Path:
    """Locate ``data/samples/``.

    Checks CINEMAIQ_SAMPLES_PATH env var first so Docker containers can mount
    the directory at a known path instead of relying on relative-to-__file__
    resolution (which breaks for non-editable installs).
    """
    env = os.environ.get("CINEMAIQ_SAMPLES_PATH")
    if env:
        return Path(env)
    # this file: data/src/cinemaiq/data/ingestion/samples.py
    return Path(__file__).resolve().parents[4] / "samples"


def load_samples(path: Path | None = None, *, limit: int | None = None) -> Iterator[Movie]:
    """Yield ``Movie`` records from the committed sample JSONL.

    Args:
        path: Override the default ``data/samples/movies.jsonl`` location.
        limit: If set, stop after ``limit`` records.
    """
    source = path or (_samples_dir() / "movies.jsonl")
    if not source.exists():
        raise FileNotFoundError(f"Sample dataset not found: {source}")

    yielded = 0
    with source.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            record = json.loads(line)
            yield Movie.model_validate(record)
            yielded += 1
            if limit is not None and yielded >= limit:
                return
