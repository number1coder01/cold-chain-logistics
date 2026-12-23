"""Operations MCP Server for auditable alerts, human decisions, and simulated execution."""

# THIS FILE MANAGES WHAT HAPPENS AFTER A POTENTIAL PROBLEM IS IDENTIFIED
# This server is responsible for creating operational alerts, 
# recording human decisions, executing approved interventions in simulated 
# mode, and retrieving operational history.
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

from src.db import dispose_engines
from src.services import operations_service

logger = logging.getLogger("mcp.operations")

MUTATING_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=False,
)

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

mcp = MCPServer(
    name="operations",
    instructions=(
        "Manages persistent operational alerts, human approval/rejection records, "
        "simulated/auditable intervention execution, and operational history retrieval."
    ),
)

# creates a new operational alert whenever the system identifies something that requires attention.
@mcp.tool(annotations=MUTATING_ANNOTATIONS)
def create_operational_alert(
    session_id: str,
    severity: str,
    action_type: str,
    proposed_action: str,
    rationale: str,
    sop_citation: str,
    synthetic_shipment_id: str | None = None,
    synthetic_vehicle_id: str | None = None,
) -> dict[str, Any]:
    """Create a persistent PENDING_APPROVAL operational alert awaiting human sign-off."""
    try:
        return operations_service.create_operational_alert(
            session_id=session_id,
            severity=severity,
            action_type=action_type,
            proposed_action=proposed_action,
            rationale=rationale,
            sop_citation=sop_citation,
            synthetic_shipment_id=synthetic_shipment_id,
            synthetic_vehicle_id=synthetic_vehicle_id,
        )
    except Exception as exc:
        logger.exception("create_operational_alert failed")
        return {"status": "error", "error": str(exc)}

# This function records the decision made by a human reviewer.
@mcp.tool(annotations=MUTATING_ANNOTATIONS)
def record_intervention_decision(
    alert_code: str,
    decision: str,
    reviewer: str = "Dispatcher",
    reviewer_notes: str = "",
    modified_action: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Record dispatcher approval, rejection, or modification decision for an operational alert."""
    try:
        return operations_service.record_intervention_decision(
            alert_code=alert_code,
            decision=decision,
            reviewer=reviewer,
            reviewer_notes=reviewer_notes,
            modified_action=modified_action,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("record_intervention_decision failed")
        return {"status": "error", "error": str(exc)}

#This is the function that takes an approved intervention and simulates its execution.
@mcp.tool(annotations=MUTATING_ANNOTATIONS)
def execute_approved_intervention(
    alert_code: str,
    executor: str = "Cloud-Chain Operations MCP (Simulated)",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Execute an approved operational intervention in simulated/auditable mode."""
    try:
        return operations_service.execute_approved_intervention(
            alert_code=alert_code,
            executor=executor,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("execute_approved_intervention failed")
        return {"status": "error", "error": str(exc)}

# This is used to retrieve operational history. 
# It is useful for a dashboard showing what has happened in the system.
@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_operational_history(
    limit: int = 25,
    status_filter: str | None = None,
) -> dict[str, Any]:
    """Retrieve persistent operational alerts, human decisions, and execution outcomes."""
    try:
        return operations_service.get_operational_history(
            limit=limit,
            status_filter=status_filter,
        )
    except Exception as exc:
        logger.exception("get_operational_history failed")
        return {"status": "error", "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Operations MCP Server")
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
