"""Tool registry abstraction — the seam where Phase 4's MCP tools plug in.

Phase 3 ships **two** built-in tools that wrap the retrieval service. Phase 4
adds 4 MCP-protocol tools (search_movies, get_movie_details, get_reviews,
compare_films) by registering them through this same interface.

A ``Tool`` is a coroutine + a JSON schema. The registry doesn't care whether
the implementation lives in-process, hits an HTTP service, or spawns an MCP
stdio subprocess — that's the implementer's problem.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from cinemaiq.core import get_logger
from pydantic import BaseModel

logger = get_logger(__name__)

ToolFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class ToolSpec:
    """Metadata for a single tool, suitable for an OpenAI tools array."""

    name: str
    description: str
    parameters: dict[str, Any]            # JSON schema
    fn: ToolFn
    tags: list[str] = field(default_factory=list)


class ToolRegistry:
    """A tiny in-memory registry. Phase 4 will hand a populated instance to the agents."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} already registered")
        self._tools[spec.name] = spec
        logger.info("tool_registry.register", name=spec.name, tags=spec.tags)

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        """Render the registry as an OpenAI ``tools`` array."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    async def invoke(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self.get(name)
        return await spec.fn(args)


# ---- Helpers for building tools from Pydantic schemas ----------------------


def tool_from_pydantic(
    *,
    name: str,
    description: str,
    args_model: type[BaseModel],
    fn: Callable[[BaseModel], Awaitable[dict[str, Any]]],
    tags: list[str] | None = None,
) -> ToolSpec:
    """Build a ToolSpec where the args dict is validated against a Pydantic model.

    Keeps every tool's schema declaration close to its implementation, instead
    of duplicating JSON schemas by hand.
    """

    async def _wrapped(args: dict[str, Any]) -> dict[str, Any]:
        parsed = args_model.model_validate(args)
        return await fn(parsed)

    return ToolSpec(
        name=name,
        description=description,
        parameters=args_model.model_json_schema(),
        fn=_wrapped,
        tags=list(tags or []),
    )
