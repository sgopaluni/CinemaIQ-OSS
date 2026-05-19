"""Cross-encoder reranker (``BAAI/bge-reranker-v2-m3``).

Lazy-loaded — see embedder for the same pattern. The reranker returns
raw logits; we apply a sigmoid to map to [0, 1] so callers can compare
across queries.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cinemaiq.core import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)


@dataclass(frozen=True)
class RerankResult:
    index: int
    score: float
    text: str


class BGEReranker:
    """Cross-encoder reranker wrapper.

    Args:
        model_name: HuggingFace cross-encoder id.
        device: ``cpu`` | ``cuda`` | ``mps``.
        max_length: Truncation length for the (query, passage) concatenation.
    """

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        max_length: int = 512,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._model: CrossEncoder | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded(self) -> CrossEncoder:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                logger.info(
                    "reranker.load",
                    model=self._model_name,
                    device=self._device,
                )
                self._model = CrossEncoder(
                    self._model_name,
                    max_length=self._max_length,
                    device=self._device,
                )
        return self._model

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        if not documents:
            return []
        model = self._ensure_loaded()
        pairs: list[tuple[str, str]] = [(query, doc) for doc in documents]
        raw_scores = model.predict(pairs, show_progress_bar=False)  # type: ignore[arg-type]
        # Cross-encoders return logits; squash to [0,1] for cross-query comparability.
        scored = [
            RerankResult(index=i, score=_sigmoid(float(s)), text=documents[i])
            for i, s in enumerate(raw_scores)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored if top_k is None else scored[:top_k]


def _sigmoid(x: float) -> float:
    # Numerically stable sigmoid.
    if x >= 0:
        ex = math.exp(-x)
        return 1.0 / (1.0 + ex)
    ex = math.exp(x)
    return ex / (1.0 + ex)
