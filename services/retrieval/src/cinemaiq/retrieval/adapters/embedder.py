"""Dense embedder for the retrieval service.

Loads ``BAAI/bge-large-en-v1.5`` via sentence-transformers. Lazy-loads the
model on first ``embed`` / ``embed_batch`` call so the FastAPI app boots
fast and unit tests don't trigger a ~1.3GB download.

bge-large produces 1024-dim L2-normalized vectors when ``normalize=True``,
which matches the Qdrant collection created by the data CLI.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from cinemaiq.core import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

# bge-* models like an instruction prefix on the query side, NOT the passage side.
_BGE_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


class SentenceTransformersEmbedder:
    """Lazy-loaded sentence-transformers embedder.

    Args:
        model_name: HuggingFace model id, e.g. ``BAAI/bge-large-en-v1.5``.
        device: ``cpu`` | ``cuda`` | ``mps`` | ``auto``. ``auto`` picks the best
            available, which on Mac is CPU since vLLM owns GPU paths elsewhere.
        dim: Declared output dim. Verified after first encode call.
    """

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "cpu",
        dim: int = 1024,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._dim = dim
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_loaded(self) -> SentenceTransformer:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "embedder.load",
                    model=self._model_name,
                    device=self._device,
                )
                self._model = SentenceTransformer(
                    self._model_name,
                    device=self._device,
                )
        return self._model

    def embed_passages(self, texts: list[str], *, normalize: bool = True) -> list[list[float]]:
        """Encode passages (no instruction prefix)."""
        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str, *, normalize: bool = True) -> list[float]:
        """Encode a query (bge expects a special prefix)."""
        return self.embed_queries([text], normalize=normalize)[0]

    def embed_queries(self, texts: list[str], *, normalize: bool = True) -> list[list[float]]:
        prefixed = [f"{_BGE_QUERY_PREFIX}{t}" for t in texts]
        return self.embed_passages(prefixed, normalize=normalize)
