"""Embedding backends used by the ingestion CLI.

Two production backends:

- ``LocalDeterministicEmbedder`` — hash-based, no model download, for quickstart
  and unit tests. **Not semantically meaningful.**
- ``RemoteEmbedder`` — POSTs to the retrieval service's ``/embed`` endpoint
  which runs ``BAAI/bge-large-en-v1.5`` (the Phase 2 default).

Picking the right backend at runtime is done via ``build_embedder``.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, runtime_checkable

import httpx

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Minimal sync interface every embedder backend implements."""

    @property
    def dim(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class LocalDeterministicEmbedder:
    """Hash-based encoder. Not semantically meaningful — Phase 1 quickstart only."""

    model_name = "cinemaiq/local-hash-v1"

    def __init__(self, *, dim: int = 1024) -> None:
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class RemoteEmbedder:
    """Calls the retrieval service's ``/embed`` endpoint.

    The retrieval service owns the actual model (``BAAI/bge-large-en-v1.5`` by
    default). This keeps the heavy ML deps in one container and ensures
    index-time and query-time vectors come from the same code path.

    Args:
        base_url: e.g. ``http://localhost:8001``.
        model_name: For metadata only; the retrieval service decides.
        dim: Vector dimensionality the collection was created with.
        batch_size: Server-side batches above this size are chunked client-side.
        timeout_seconds: Per-request timeout.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str = "BAAI/bge-large-en-v1.5",
        dim: int = 1024,
        batch_size: int = 32,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._dim = dim
        self.batch_size = batch_size
        self._client = httpx.Client(timeout=timeout_seconds)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            resp = self._client.post(
                f"{self.base_url}/embed",
                json={"texts": chunk, "normalize": True},
            )
            resp.raise_for_status()
            out.extend(resp.json()["vectors"])
        return out


def build_embedder(
    backend: str,
    *,
    dim: int = 1024,
    model_name: str | None = None,
    retrieval_url: str | None = None,
) -> Embedder:
    """Factory for embedders.

    Backends:
        - ``local``: in-process hash embedder.
        - ``remote`` (alias: ``sentence-transformers``): calls retrieval ``/embed``.
        - ``bedrock``: Phase 4 — not yet implemented.
    """
    if backend == "local":
        return LocalDeterministicEmbedder(dim=dim)
    if backend in {"remote", "sentence-transformers"}:
        if not retrieval_url:
            raise ValueError(
                "retrieval_url is required for the remote embedder "
                "(set RETRIEVAL_URL or pass --retrieval-url)"
            )
        return RemoteEmbedder(
            base_url=retrieval_url,
            model_name=model_name or "BAAI/bge-large-en-v1.5",
            dim=dim,
        )
    if backend == "bedrock":
        raise NotImplementedError(
            "Bedrock embedder lands in Phase 4. Use 'remote' for Phase 2."
        )
    raise ValueError(f"Unknown embedding backend: {backend}")
