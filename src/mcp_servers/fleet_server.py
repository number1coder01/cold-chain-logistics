"""Fleet Data MCP Server exposing strictly read-only telemetry operations."""

# This file is wrapping and exposing fleet_service.py functionality through the MCP protocol.
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Configure logging strictly to stderr before MCP stdio transport binds stdout.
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

from src.db import dispose_engines
from src.services import fleet_service
from src.sql_guard import SQLValidationError

logger = logging.getLogger("mcp.fleet_data")

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

mcp = MCPServer(
    name="fleet-data",
    instructions=(
        "Provides read-only access to active cold-chain fleet telemetry via "
        "FDE_VIEWS.VW_ACTIVE_FLEET. Raw dbo tables and write SQL are strictly blocked. "
        "Synthetic_Shipment_ID (SYN-SHP-*) and Synthetic_Vehicle_ID (SYN-VEH-*) are "
        "deterministic derived identifiers."
    ),
)


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def query_fleet_near_location(
    latitude: float,
    longitude: float,
    radius_deg: float = 0.8,
    min_temp_c: float | None = None,
    only_high_risk: bool = False,
    limit: int = 15,
) -> dict[str, Any]:
    """Query active fleet telemetry within a GPS bounding box around (latitude, longitude)."""
    try:
        return fleet_service.query_fleet_near_location(
            latitude=latitude,
            longitude=longitude,
            radius_deg=radius_deg,
            min_temp_c=min_temp_c,
            only_high_risk=only_high_risk,
            limit=limit,
        )
    except Exception as exc:
        logger.exception("query_fleet_near_location failed")
        return {"status": "error", "error": str(exc)}


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_at_risk_shipments(
    temp_threshold_c: float = 4.0,
    port_congestion_threshold: float = 7.0,
    min_delay_probability: float = 0.65,
    limit: int = 15,
) -> dict[str, Any]:
    """Retrieve shipments exceeding temperature, port congestion, or High Risk + delay thresholds."""
    try:
        return fleet_service.get_at_risk_shipments(
            temp_threshold_c=temp_threshold_c,
            port_congestion_threshold=port_congestion_threshold,
            min_delay_probability=min_delay_probability,
            limit=limit,
        )
    except Exception as exc:
        logger.exception("get_at_risk_shipments failed")
        return {"status": "error", "error": str(exc)}


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_vehicle_telemetry_history(
    synthetic_vehicle_id: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    radius_deg: float = 0.35,
    limit: int = 20,
) -> dict[str, Any]:
    """Retrieve chronological telemetry readings and deterministic temperature trend analysis."""
    try:
        return fleet_service.get_vehicle_telemetry_history(
            synthetic_vehicle_id=synthetic_vehicle_id,
            latitude=latitude,
            longitude=longitude,
            radius_deg=radius_deg,
            limit=limit,
        )
    except Exception as exc:
        logger.exception("get_vehicle_telemetry_history failed")
        return {"status": "error", "error": str(exc)}


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_fleet_summary_metrics() -> dict[str, Any]:
    """Return aggregate fleet health, temperature breach counts, and risk counts."""
    try:
        return fleet_service.get_fleet_summary_metrics()
    except Exception as exc:
        logger.exception("get_fleet_summary_metrics failed")
        return {"status": "error", "error": str(exc)}


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def execute_validated_readonly_query(sql_query: str) -> dict[str, Any]:
    """Execute a strictly validated read-only T-SQL SELECT/WITH query over FDE_VIEWS.VW_ACTIVE_FLEET."""
    try:
        return fleet_service.execute_validated_readonly_query(sql_query=sql_query)
    except SQLValidationError as exc:
        return {"status": "blocked", "error": str(exc)}
    except Exception as exc:
        logger.exception("execute_validated_readonly_query failed")
        return {"status": "error", "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fleet Data MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
    )
    args = parser.parse_args()
    try:
        mcp.run(transport=args.transport)
    finally:
        dispose_engines()


if __name__ == "__main__":
    main()
