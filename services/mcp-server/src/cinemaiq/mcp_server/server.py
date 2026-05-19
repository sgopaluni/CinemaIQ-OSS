"""Stdio MCP server entry point.

Run with:  cinemaiq-mcp-stdio
Claude Desktop config example:
  {
    "mcpServers": {
      "cinemaiq": {
        "command": "cinemaiq-mcp-stdio",
        "env": {"RETRIEVAL_URL": "http://localhost:8001"}
      }
    }
  }
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from cinemaiq.core import configure_logging, get_logger
from cinemaiq.mcp_server.tools.definitions import TOOL_DEFS, MovieToolHandler

logger = get_logger(__name__)

mcp_app = Server("cinemaiq-movies")
_handler: MovieToolHandler | None = None


@mcp_app.list_tools()  # type: ignore[no-untyped-call, untyped-decorator]
async def list_tools() -> list[types.Tool]:
    return TOOL_DEFS


@mcp_app.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    global _handler
    if _handler is None:
        raise RuntimeError("handler not initialized")
    return await _handler.dispatch(name, arguments)


async def _run() -> None:
    configure_logging()
    retrieval_url = os.environ.get("RETRIEVAL_URL", "http://retrieval:8001")

    global _handler
    _handler = MovieToolHandler(retrieval_url)

    logger.info("mcp_server.stdio.start", retrieval_url=retrieval_url)
    try:
        async with stdio_server() as (read_stream, write_stream):
            await mcp_app.run(read_stream, write_stream, mcp_app.create_initialization_options())
    finally:
        if _handler:
            await _handler.aclose()


def run_stdio() -> None:
    """Entry point for ``cinemaiq-mcp-stdio`` script."""
    asyncio.run(_run())
