"""Verify both clients structurally satisfy the ChatLLM Protocol."""

from __future__ import annotations

import pytest

from cinemaiq.llm_clients import BedrockChatClient, ChatLLM, VLLMChatClient


@pytest.mark.unit
def test_bedrock_client_implements_protocol() -> None:
    client = BedrockChatClient(model_id="stub", region="us-east-1")
    assert isinstance(client, ChatLLM)


@pytest.mark.unit
def test_vllm_client_implements_protocol() -> None:
    client = VLLMChatClient(base_url="http://localhost:8004/v1", api_key="x", model="stub")
    assert isinstance(client, ChatLLM)
