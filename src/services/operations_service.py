"""Persistent operational intervention and audit logging service.

All operational actions are explicitly marked as simulated/auditable actions
(`IsSimulated=1`) unless real external dispatch integrations are explicitly added.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text

from src.config import Settings, get_settings
from src.db import sql_connection

logger = logging.getLogger(__name__)

VALID_SEVERITIES = {"LOW", "MODERATE", "HIGH", "CRITICAL"}
VALID_DECISIONS = {"APPROVED", "REJECTED", "MODIFIED_AND_APPROVED"}

# Process-local fallback store used ONLY if SQL Server OperationalInterventions
# is unavailable or has not yet been provisioned via scripts/init_db.py.
_MEM_LOCK = threading.Lock()
_MEM_INTERVENTIONS: dict[str, dict[str, Any]] = {}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _serialize_payload(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, default=str, ensure_ascii=False)


def write_audit_event(
    session_id: str,
    node_executed: str,
    tool_name: str,
    payload: Any,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Append an audit trace event to `FDE_VIEWS.AgentAuditLog` via least-privilege credentials."""
    cfg = settings or get_settings()
    if not cfg.sql_agent_password:
        return {"persisted": False, "reason": "SQL_AGENT_PASSWORD not configured"}

    content_text = _serialize_payload(payload)
    try:
        with sql_connection("agent", settings=cfg) as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO FDE_VIEWS.AgentAuditLog (SessionID, NodeExecuted, ToolName, Content)
                    VALUES (:session_id, :node_name, :tool_name, :content)
                    """
                ),
                {
                    "session_id": (session_id or "unknown")[:50],
                    "node_name": (node_executed or "unknown")[:50],
                    "tool_name": (tool_name or "unknown")[:100],
                    "content": content_text,
                },
            )
            conn.commit()
        return {"persisted": True, "table": "FDE_VIEWS.AgentAuditLog"}
    except Exception as exc:
        logger.warning("Audit log SQL write skipped (%s): %s", node_executed, exc)
        return {"persisted": False, "reason": str(exc)}


def create_operational_alert(
    session_id: str,
    severity: str,
    action_type: str,
    proposed_action: str,
    rationale: str,
    sop_citation: str,
    synthetic_shipment_id: str | None = None,
    synthetic_vehicle_id: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Create a persistent PENDING_APPROVAL operational alert and audit entry."""
    norm_severity = (severity or "").strip().upper()
    if norm_severity not in VALID_SEVERITIES:
        raise ValueError(f"severity must be one of {sorted(VALID_SEVERITIES)}")
    if not (action_type or "").strip() or not (proposed_action or "").strip():
        raise ValueError("action_type and proposed_action must be non-empty.")

    cfg = settings or get_settings()
    alert_code = f"ALT-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    now_iso = _utc_now_iso()

    record = {
        "alert_code": alert_code,
        "created_at": now_iso,
        "updated_at": now_iso,
        "session_id": (session_id or "unknown")[:64],
        "synthetic_shipment_id": (synthetic_shipment_id or "")[:32] or None,
        "synthetic_vehicle_id": (synthetic_vehicle_id or "")[:32] or None,
        "severity": norm_severity,
        "action_type": action_type.strip()[:64],
        "proposed_action": proposed_action.strip(),
        "rationale": (rationale or "").strip(),
        "sop_citation": (sop_citation or "").strip()[:500],
        "status": "PENDING_APPROVAL",
        "reviewer": None,
        "reviewer_notes": None,
        "execution_outcome": None,
        "is_simulated": True,
    }

    persisted_to_db = False
    db_error: str | None = None
    if cfg.sql_agent_password:
        try:
            with sql_connection("agent", settings=cfg) as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO FDE_VIEWS.OperationalInterventions (
                            AlertCode, SessionID, SyntheticShipmentID, SyntheticVehicleID,
                            Severity, ActionType, ProposedAction, Rationale, SOPCitation,
                            Status, IsSimulated
                        ) VALUES (
                            :alert_code, :session_id, :synthetic_shipment_id, :synthetic_vehicle_id,
                            :severity, :action_type, :proposed_action, :rationale, :sop_citation,
                            :status, :is_simulated
                        )
                        """
                    ),
                    {
                        "alert_code": record["alert_code"],
                        "session_id": record["session_id"],
                        "synthetic_shipment_id": record["synthetic_shipment_id"],
                        "synthetic_vehicle_id": record["synthetic_vehicle_id"],
                        "severity": record["severity"],
                        "action_type": record["action_type"],
                        "proposed_action": record["proposed_action"],
                        "rationale": record["rationale"],
                        "sop_citation": record["sop_citation"],
                        "status": record["status"],
                        "is_simulated": 1,
                    },
                )
                conn.commit()
            persisted_to_db = True
        except Exception as exc:
            db_error = str(exc)
            logger.warning("Could not persist operational alert %s to SQL Server: %s", alert_code, exc)

    with _MEM_LOCK:
        _MEM_INTERVENTIONS[alert_code] = record

    write_audit_event(
        session_id=session_id,
        node_executed="operations_mcp",
        tool_name="create_operational_alert",
        payload={**record, "persisted_to_db": persisted_to_db},
        settings=cfg,
    )
    return {
        "status": "ok",
        "persisted_to_db": persisted_to_db,
        "db_warning": db_error,
        "alert": record,
    }


def record_intervention_decision(
    alert_code: str,
    decision: str,
    reviewer: str = "Dispatcher",
    reviewer_notes: str = "",
    modified_action: str | None = None,
    session_id: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Record human approval, rejection, or modification decision for an alert."""
    code = (alert_code or "").strip()
    norm_decision = (decision or "").strip().upper()
    if not code:
        raise ValueError("alert_code is required.")
    if norm_decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {sorted(VALID_DECISIONS)}")

    cfg = settings or get_settings()
    now_iso = _utc_now_iso()
    updated_db = False
    db_error: str | None = None

    if cfg.sql_agent_password:
        try:
            with sql_connection("agent", settings=cfg) as conn:
                if modified_action and modified_action.strip():
                    result = conn.execute(
                        text(
                            """
                            UPDATE FDE_VIEWS.OperationalInterventions
                            SET Status = :status,
                                ProposedAction = :proposed_action,
                                Reviewer = :reviewer,
                                ReviewerNotes = :reviewer_notes,
                                UpdatedAt = GETDATE()
                            WHERE AlertCode = :alert_code
                            """
                        ),
                        {
                            "status": norm_decision,
                            "proposed_action": modified_action.strip(),
                            "reviewer": (reviewer or "Dispatcher")[:100],
                            "reviewer_notes": reviewer_notes or "",
                            "alert_code": code,
                        },
                    )
                else:
                    result = conn.execute(
                        text(
                            """
                            UPDATE FDE_VIEWS.OperationalInterventions
                            SET Status = :status,
                                Reviewer = :reviewer,
                                ReviewerNotes = :reviewer_notes,
                                UpdatedAt = GETDATE()
                            WHERE AlertCode = :alert_code
                            """
                        ),
                        {
                            "status": norm_decision,
                            "reviewer": (reviewer or "Dispatcher")[:100],
                            "reviewer_notes": reviewer_notes or "",
                            "alert_code": code,
                        },
                    )
                conn.commit()
                updated_db = (result.rowcount or 0) > 0
        except Exception as exc:
            db_error = str(exc)
            logger.warning("Failed updating decision for %s in SQL Server: %s", code, exc)

    with _MEM_LOCK:
        mem_rec = _MEM_INTERVENTIONS.get(code)
        if mem_rec is not None:
            mem_rec["status"] = norm_decision
            if modified_action and modified_action.strip():
                mem_rec["proposed_action"] = modified_action.strip()
            mem_rec["reviewer"] = (reviewer or "Dispatcher")[:100]
            mem_rec["reviewer_notes"] = reviewer_notes or ""
            mem_rec["updated_at"] = now_iso

    if not updated_db and mem_rec is None:
        return {
            "status": "error",
            "error": f"AlertCode '{code}' not found.",
            "db_warning": db_error,
        }

    write_audit_event(
        session_id=session_id or (mem_rec["session_id"] if mem_rec else code),
        node_executed="approval_gate",
        tool_name="record_intervention_decision",
        payload={
            "alert_code": code,
            "decision": norm_decision,
            "reviewer": reviewer,
            "reviewer_notes": reviewer_notes,
            "modified_action": modified_action,
            "persisted_to_db": updated_db,
        },
        settings=cfg,
    )
    return {
        "status": "ok",
        "alert_code": code,
        "decision": norm_decision,
        "reviewer": reviewer,
        "persisted_to_db": updated_db,
        "db_warning": db_error,
    }


def execute_approved_intervention(
    alert_code: str,
    executor: str = "Cloud-Chain Operations MCP (Simulated)",
    session_id: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute an approved intervention in simulated/auditable mode after verifying approval."""
    code = (alert_code or "").strip()
    if not code:
        raise ValueError("alert_code is required.")

    cfg = settings or get_settings()
    current_row: dict[str, Any] | None = None
    db_error: str | None = None

    if cfg.sql_agent_password:
        try:
            with sql_connection("agent", settings=cfg) as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT AlertCode, SessionID, SyntheticShipmentID, SyntheticVehicleID,
                               ActionType, ProposedAction, Status
                        FROM FDE_VIEWS.OperationalInterventions
                        WHERE AlertCode = :alert_code
                        """
                    ),
                    {"alert_code": code},
                ).mappings().first()
                if row:
                    current_row = dict(row)
        except Exception as exc:
            db_error = str(exc)

    if current_row is None:
        with _MEM_LOCK:
            mem = _MEM_INTERVENTIONS.get(code)
            if mem:
                current_row = {
                    "AlertCode": mem["alert_code"],
                    "SessionID": mem["session_id"],
                    "SyntheticShipmentID": mem["synthetic_shipment_id"],
                    "SyntheticVehicleID": mem["synthetic_vehicle_id"],
                    "ActionType": mem["action_type"],
                    "ProposedAction": mem["proposed_action"],
                    "Status": mem["status"],
                }

    if current_row is None:
        return {"status": "error", "error": f"AlertCode '{code}' not found."}

    if current_row["Status"] not in {"APPROVED", "MODIFIED_AND_APPROVED"}:
        return {
            "status": "blocked",
            "error": (
                f"Cannot execute alert '{code}' with status '{current_row['Status']}'. "
                "Human approval (APPROVED or MODIFIED_AND_APPROVED) is mandatory."
            ),
        }

    outcome = (
        f"[SIMULATED EXECUTION @ {_utc_now_iso()}] Executed '{current_row['ActionType']}' "
        f"for target ({current_row.get('SyntheticShipmentID') or 'N/A'} / "
        f"{current_row.get('SyntheticVehicleID') or 'N/A'}): {current_row['ProposedAction']} "
        f"(Executor: {executor})"
    )

    persisted_to_db = False
    if cfg.sql_agent_password:
        try:
            with sql_connection("agent", settings=cfg) as conn:
                conn.execute(
                    text(
                        """
                        UPDATE FDE_VIEWS.OperationalInterventions
                        SET Status = 'EXECUTED_SIMULATED',
                            ExecutionOutcome = :outcome,
                            IsSimulated = 1,
                            UpdatedAt = GETDATE()
                        WHERE AlertCode = :alert_code
                        """
                    ),
                    {"outcome": outcome, "alert_code": code},
                )
                conn.commit()
            persisted_to_db = True
        except Exception as exc:
            db_error = str(exc)

    with _MEM_LOCK:
        if code in _MEM_INTERVENTIONS:
            _MEM_INTERVENTIONS[code]["status"] = "EXECUTED_SIMULATED"
            _MEM_INTERVENTIONS[code]["execution_outcome"] = outcome
            _MEM_INTERVENTIONS[code]["updated_at"] = _utc_now_iso()

    write_audit_event(
        session_id=session_id or current_row.get("SessionID") or code,
        node_executed="execute_action",
        tool_name="execute_approved_intervention",
        payload={
            "alert_code": code,
            "outcome": outcome,
            "is_simulated": True,
            "persisted_to_db": persisted_to_db,
        },
        settings=cfg,
    )
    return {
        "status": "ok",
        "alert_code": code,
        "execution_status": "EXECUTED_SIMULATED",
        "is_simulated": True,
        "outcome": outcome,
        "persisted_to_db": persisted_to_db,
        "db_warning": db_error,
    }


def get_operational_history(
    limit: int = 25,
    status_filter: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve operational intervention alerts and outcomes across restarts."""
    cfg = settings or get_settings()
    capped_limit = max(1, min(int(limit), 200))

    if cfg.sql_agent_password:
        try:
            with sql_connection("agent", settings=cfg) as conn:
                if status_filter and status_filter.strip():
                    sql = """
                        SELECT TOP (:limit)
                            InterventionID, AlertCode, CreatedAt, UpdatedAt, SessionID,
                            SyntheticShipmentID, SyntheticVehicleID, Severity, ActionType,
                            ProposedAction, Rationale, SOPCitation, Status, Reviewer,
                            ReviewerNotes, ExecutionOutcome, IsSimulated
                        FROM FDE_VIEWS.OperationalInterventions
                        WHERE Status = :status_filter
                        ORDER BY CreatedAt DESC
                    """
                    rows = conn.execute(
                        text(sql),
                        {"limit": capped_limit, "status_filter": status_filter.strip().upper()},
                    ).mappings().all()
                else:
                    sql = """
                        SELECT TOP (:limit)
                            InterventionID, AlertCode, CreatedAt, UpdatedAt, SessionID,
                            SyntheticShipmentID, SyntheticVehicleID, Severity, ActionType,
                            ProposedAction, Rationale, SOPCitation, Status, Reviewer,
                            ReviewerNotes, ExecutionOutcome, IsSimulated
                        FROM FDE_VIEWS.OperationalInterventions
                        ORDER BY CreatedAt DESC
                    """
                    rows = conn.execute(text(sql), {"limit": capped_limit}).mappings().all()

            return {
                "status": "ok",
                "source": "FDE_VIEWS.OperationalInterventions",
                "count": len(rows),
                "records": [
                    {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in dict(r).items()}
                    for r in rows
                ],
            }
        except Exception as exc:
            logger.warning("Reading OperationalInterventions from SQL failed: %s", exc)

    with _MEM_LOCK:
        mem_rows = list(_MEM_INTERVENTIONS.values())
    if status_filter and status_filter.strip():
        target = status_filter.strip().upper()
        mem_rows = [r for r in mem_rows if r.get("status") == target]
    mem_rows = sorted(mem_rows, key=lambda x: x["created_at"], reverse=True)[:capped_limit]
    return {
        "status": "ok",
        "source": "in_memory_fallback",
        "count": len(mem_rows),
        "records": mem_rows,
    }


def get_audit_history(
    limit: int = 50,
    session_id: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Read audit history from FDE_VIEWS.AgentAuditLog (requires admin credentials)."""
    cfg = settings or get_settings()
    capped_limit = max(1, min(int(limit), 500))

    with sql_connection("admin", settings=cfg) as conn:
        if session_id and session_id.strip():
            sql = """
                SELECT TOP (:limit) LogID, Timestamp, SessionID, NodeExecuted, ToolName, Content
                FROM FDE_VIEWS.AgentAuditLog
                WHERE SessionID = :session_id
                ORDER BY Timestamp DESC
            """
            rows = conn.execute(
                text(sql),
                {"limit": capped_limit, "session_id": session_id.strip()[:50]},
            ).mappings().all()
        else:
            sql = """
                SELECT TOP (:limit) LogID, Timestamp, SessionID, NodeExecuted, ToolName, Content
                FROM FDE_VIEWS.AgentAuditLog
                ORDER BY Timestamp DESC
            """
            rows = conn.execute(text(sql), {"limit": capped_limit}).mappings().all()

    return {
        "status": "ok",
        "source": "FDE_VIEWS.AgentAuditLog",
        "count": len(rows),
        "records": [
            {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in dict(r).items()}
            for r in rows
        ],
    }
