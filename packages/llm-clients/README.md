# cinemaiq-llm-clients

Adapter layer over the LLMs CinemaIQ talks to. Two concrete clients:

- `cinemaiq.llm_clients.bedrock.BedrockChatClient` — AWS Bedrock, async via the Bedrock Runtime SDK.
- `cinemaiq.llm_clients.vllm.VLLMChatClient` — OpenAI-compatible HTTP client for the local vLLM server.

Both implement the `cinemaiq.llm_clients.base.ChatLLM` Protocol so callers stay backend-agnostic. Phase 4 fleshes out the implementations; Phase 1 ships interfaces + stubs.
