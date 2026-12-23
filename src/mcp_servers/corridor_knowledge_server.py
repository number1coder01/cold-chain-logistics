"""Weather, Corridor & SOP Knowledge MCP Server."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from src.services import corridor_service

logger = logging.getLogger("mcp.corridor_knowledge")

READ_ONLY_EXTERNAL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=True,
)

mcp = MCPServer(
    name="corridor-knowledge",
    instructions=(
        "Provides live Open-Meteo weather observations, transparent weather-derived advisories, "
        "and Pinecone-backed cold-chain SOP compliance retrieval with source citations."
    ),
)


@mcp.tool(annotations=READ_ONLY_EXTERNAL_ANNOTATIONS)
def fetch_corridor_conditions(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch live Open-Meteo weather at (latitude, longitude) and a weather-only transit advisory."""
    try:
        return corridor_service.fetch_corridor_conditions(
            latitude=latitude,
            longitude=longitude,
        )
    except Exception as exc:
        logger.exception("fetch_corridor_conditions failed")
        return {"status": "error", "error": str(exc)}


@mcp.tool(annotations=READ_ONLY_EXTERNAL_ANNOTATIONS)
def search_compliance_sop(
    query: str,
    top_k: int = 4,
    min_score: float = 0.0,
) -> dict[str, Any]:
    """Search indexed cold-chain SOP compliance documents in Pinecone with source citations and scores."""
    try:
        return corridor_service.search_compliance_sop(
            query=query,
            top_k=top_k,
            min_score=min_score,
        )
    except Exception as exc:
        logger.exception("search_compliance_sop failed")
        return {"status": "error", "error": str(exc)}


@mcp.tool(annotations=READ_ONLY_EXTERNAL_ANNOTATIONS)
def list_sop_sources() -> dict[str, Any]:
    """List available SOP compliance documents and their MD5 ingestion cache metadata."""
    try:
        return corridor_service.list_sop_sources()
    except Exception as exc:
        logger.exception("list_sop_sources failed")
        return {"status": "error", "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Corridor & Knowledge MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
