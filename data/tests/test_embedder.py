"""Unit tests for the embedders."""

from __future__ import annotations

import math

import httpx
import pytest
import respx

from cinemaiq.data.pipelines.embedder import (
    LocalDeterministicEmbedder,
    RemoteEmbedder,
    build_embedder,
)


@pytest.mark.unit
def test_local_embedder_dim_matches_request() -> None:
    e = LocalDeterministicEmbedder(dim=512)
    assert e.dim == 512
    assert len(e.embed("hello world")) == 512


@pytest.mark.unit
def test_local_embedder_is_deterministic() -> None:
    e = LocalDeterministicEmbedder(dim=256)
    assert e.embed("Inception (2010)") == e.embed("Inception (2010)")


@pytest.mark.unit
def test_local_embedder_unit_norm() -> None:
    e = LocalDeterministicEmbedder(dim=128)
    vec = e.embed("the matrix")
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-9


@pytest.mark.unit
def test_local_embedder_empty_string_safe() -> None:
    e = LocalDeterministicEmbedder(dim=64)
    vec = e.embed("")
    assert len(vec) == 64
    assert any(x != 0.0 for x in vec)


@pytest.mark.unit
def test_build_embedder_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown embedding backend"):
        build_embedder("does-not-exist")


@pytest.mark.unit
def test_build_embedder_local_returns_deterministic() -> None:
    e = build_embedder("local", dim=64)
    assert isinstance(e, LocalDeterministicEmbedder)
    assert e.dim == 64


@pytest.mark.unit
def test_build_embedder_remote_requires_url() -> None:
    with pytest.raises(ValueError, match="retrieval_url"):
        build_embedder("remote")
    with pytest.raises(ValueError, match="retrieval_url"):
        build_embedder("sentence-transformers")


@pytest.mark.unit
def test_build_embedder_remote_constructs_remote_embedder() -> None:
    e = build_embedder("remote", retrieval_url="http://retrieval:8001", dim=1024)
    assert isinstance(e, RemoteEmbedder)
    assert e.dim == 1024


@pytest.mark.unit
def test_build_embedder_bedrock_still_phase4() -> None:
    with pytest.raises(NotImplementedError, match="Phase 4"):
        build_embedder("bedrock")


@pytest.mark.unit
@respx.mock
def test_remote_embedder_batches_and_collects() -> None:
    route = respx.post("http://retrieval:8001/embed").mock(
        return_value=httpx.Response(200, json={"vectors": [[0.1] * 4, [0.2] * 4]})
    )
    e = RemoteEmbedder(base_url="http://retrieval:8001", dim=4, batch_size=2)
    vecs = e.embed_batch(["a", "b"])
    assert vecs == [[0.1] * 4, [0.2] * 4]
    assert route.call_count == 1


@pytest.mark.unit
@respx.mock
def test_remote_embedder_chunks_large_inputs() -> None:
    # batch_size=2 → 5 texts triggers 3 POSTs (2 + 2 + 1).
    route = respx.post("http://retrieval:8001/embed").mock(
        side_effect=[
            httpx.Response(200, json={"vectors": [[1.0] * 4, [2.0] * 4]}),
            httpx.Response(200, json={"vectors": [[3.0] * 4, [4.0] * 4]}),
            httpx.Response(200, json={"vectors": [[5.0] * 4]}),
        ]
    )
    e = RemoteEmbedder(base_url="http://retrieval:8001", dim=4, batch_size=2)
    vecs = e.embed_batch(["a", "b", "c", "d", "e"])
    assert len(vecs) == 5
    assert route.call_count == 3
