"""Fleet telemetry query and trend analysis service over FDE_VIEWS.VW_ACTIVE_FLEET."""

# python functions that retreive and analyse fleet data
from __future__ import annotations

import hashlib
import logging
import math
import struct
import time
from typing import Any

from sqlalchemy import text

from src.config import Settings, get_settings
from src.db import sql_connection
from src.sql_guard import SQLValidationError, validate_readonly_fleet_sql

logger = logging.getLogger(__name__)

_BASE_COLUMNS = (
    "Timestamp",
    "Latitude",
    "Longitude",
    "Current_Temperature_C",
    "Cargo_Condition_Code",
    "Risk_Classification",
    "Delay_Probability",
    "Port_Congestion_Level",
    "Route_Risk_Index",
)

_VIEW_HAS_SYNTHETIC_IDS: bool | None = None

# takes coordinates -> rounds them off -> creates a string -> generated a sha-256 hash
# uses part of that hash to create an identifier 
# this way applcn can identify telemetry records consistently even when the 
# real shipment and vehicle IDs are missing or unstable
def _compute_synthetic_shipment_id(record: dict[str, Any]) -> str:
    """Compute deterministic synthetic shipment ID matching SQL Server view hashing."""
    ts = str(record.get("Timestamp") or "")
    vals = [
        float(record.get("Latitude") or 0.0),
        float(record.get("Longitude") or 0.0),
        float(record.get("Current_Temperature_C") or 0.0),
        float(record.get("Cargo_Condition_Code") or 0.0),
    ]
    packed = "|".join(
        [ts, *(struct.pack(">d", v).hex().upper() for v in vals)]
    )
    digest = hashlib.sha256(packed.encode("utf-8")).hexdigest().upper()
    return f"SYN-SHP-{digest[-12:]}"


def _compute_synthetic_vehicle_id(latitude: float | None, longitude: float | None) -> str:
    """Compute deterministic synthetic vehicle-corridor ID from rounded coordinates."""
    lat_str = f"{round(float(latitude or 0.0), 1):8.1f}"
    lon_str = f"{round(float(longitude or 0.0), 1):8.1f}"
    digest = hashlib.sha256(f"{lat_str}|{lon_str}".encode("utf-8")).hexdigest().upper()
    return f"SYN-VEH-{digest[-8:]}"

# Detecting whether SQL Server already provides IDs
def _detect_synthetic_id_columns(conn: Any) -> bool:
    """Check once whether VW_ACTIVE_FLEET already exposes Synthetic_* columns."""
    global _VIEW_HAS_SYNTHETIC_IDS
    if _VIEW_HAS_SYNTHETIC_IDS is not None:
        return _VIEW_HAS_SYNTHETIC_IDS
    cursor = conn.execute(text("SELECT TOP 0 * FROM FDE_VIEWS.VW_ACTIVE_FLEET"))
    cols = {col.lower() for col in cursor.keys()}
    _VIEW_HAS_SYNTHETIC_IDS = (
        "synthetic_shipment_id" in cols and "synthetic_vehicle_id" in cols
    )
    return _VIEW_HAS_SYNTHETIC_IDS


def _select_clause(has_synthetic_ids: bool) -> str:
    if has_synthetic_ids:
        return "Synthetic_Shipment_ID, Synthetic_Vehicle_ID, " + ", ".join(_BASE_COLUMNS)
    return ", ".join(_BASE_COLUMNS)

# This converts a database row into a Python dictionary
def _normalize_row(columns: list[str], row: Any) -> dict[str, Any]:
    item: dict[str, Any] = {}
    for col, val in zip(columns, row):
        if isinstance(val, float):
            item[col] = round(val, 6)
        else:
            item[col] = val
    if "Synthetic_Shipment_ID" not in item:
        item["Synthetic_Shipment_ID"] = _compute_synthetic_shipment_id(item)
    if "Synthetic_Vehicle_ID" not in item:
        item["Synthetic_Vehicle_ID"] = _compute_synthetic_vehicle_id(
            item.get("Latitude"),
            item.get("Longitude"),
        )
    return item


def analyze_temperature_trend(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyze temperature progression across ordered telemetry points."""
    temps = [
        float(r["Current_Temperature_C"])
        for r in records
        if r.get("Current_Temperature_C") is not None
    ]
    if not temps:
        return {
            "point_count": 0,
            "latest_temp_c": None,
            "earliest_temp_c": None,
            "min_temp_c": None,
            "max_temp_c": None,
            "temp_delta_c": None,
            "slope_c_per_reading": None,
            "rising": False,
            "approaching_breach": False,
            "breaching_now": False,
            "trend_status": "NO_DATA",
        }

    earliest = temps[0]
    latest = temps[-1]
    delta = round(latest - earliest, 3)
    slope = round(delta / max(len(temps) - 1, 1), 3) if len(temps) > 1 else 0.0
    rising = len(temps) > 1 and delta > 0.2
    breaching_now = latest > 4.0
    approaching_breach = (not breaching_now) and (latest >= 2.5 and (rising or latest >= 3.5))

    if breaching_now:
        trend_status = "CRITICAL_BREACH"
    elif approaching_breach:
        trend_status = "APPROACHING_THRESHOLD"
    elif latest < 0.0:
        trend_status = "SUBZERO_EXCURSION"
    else:
        trend_status = "WITHIN_NORMAL_RANGE"

    return {
        "point_count": len(temps),
        "latest_temp_c": round(latest, 3),
        "earliest_temp_c": round(earliest, 3),
        "min_temp_c": round(min(temps), 3),
        "max_temp_c": round(max(temps), 3),
        "temp_delta_c": delta,
        "slope_c_per_reading": slope,
        "rising": rising,
        "approaching_breach": approaching_breach,
        "breaching_now": breaching_now,
        "trend_status": trend_status,
    }


def query_fleet_near_location(
    latitude: float,
    longitude: float,
    radius_deg: float = 0.8,
    min_temp_c: float | None = None,
    only_high_risk: bool = False,
    limit: int = 15,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Query active fleet telemetry within a coordinate bounding box."""
    lat = float(latitude)
    lon = float(longitude)
    radius = float(radius_deg)
    if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(radius)):
        raise ValueError("Coordinates and radius_deg must be finite numbers.")
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise ValueError("Coordinates out of valid WGS84 bounds.")
    if not (0.01 <= radius <= 20.0):
        raise ValueError("radius_deg must be between 0.01 and 20.0.")

    cfg = settings or get_settings()
    capped_limit = max(1, min(int(limit), cfg.sql_max_rows))
    started = time.perf_counter()

    with sql_connection("agent", settings=cfg) as conn:
        has_syn = _detect_synthetic_id_columns(conn)
        clauses = [
            "Latitude BETWEEN :min_lat AND :max_lat",
            "Longitude BETWEEN :min_lon AND :max_lon",
        ]
        params: dict[str, Any] = {
            "limit": capped_limit,
            "min_lat": lat - radius,
            "max_lat": lat + radius,
            "min_lon": lon - radius,
            "max_lon": lon + radius,
        }
        if min_temp_c is not None:
            clauses.append("Current_Temperature_C >= :min_temp_c")
            params["min_temp_c"] = float(min_temp_c)
        if only_high_risk:
            clauses.append("Risk_Classification = 'High Risk'")

        sql = (
            f"SELECT TOP (:limit) {_select_clause(has_syn)} "
            "FROM FDE_VIEWS.VW_ACTIVE_FLEET "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY Current_Temperature_C DESC, Delay_Probability DESC, Timestamp DESC"
        )
        cursor = conn.execute(text(sql), params)
        cols = list(cursor.keys())
        records = [_normalize_row(cols, row) for row in cursor.fetchall()]

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "status": "ok",
        "source": "FDE_VIEWS.VW_ACTIVE_FLEET",
        "synthetic_id_notice": (
            "Synthetic_Shipment_ID (SYN-SHP-*) and Synthetic_Vehicle_ID (SYN-VEH-*) "
            "are deterministic derived identifiers; native carrier IDs do not exist in legacy telemetry."
        ),
        "query_window": {
            "center_lat": lat,
            "center_lon": lon,
            "radius_deg": radius,
        },
        "count": len(records),
        "duration_ms": elapsed_ms,
        "records": records,
    }


def get_at_risk_shipments(
    temp_threshold_c: float = 4.0,
    port_congestion_threshold: float = 7.0,
    min_delay_probability: float = 0.65,
    limit: int = 15,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve shipments exceeding temperature, port congestion, or escalation thresholds."""
    cfg = settings or get_settings()
    capped_limit = max(1, min(int(limit), cfg.sql_max_rows))
    started = time.perf_counter()

    with sql_connection("agent", settings=cfg) as conn:
        has_syn = _detect_synthetic_id_columns(conn)
        sql = (
            f"SELECT TOP (:limit) {_select_clause(has_syn)} "
            "FROM FDE_VIEWS.VW_ACTIVE_FLEET "
            "WHERE Current_Temperature_C > :temp_thresh "
            "   OR Port_Congestion_Level > :port_thresh "
            "   OR (Risk_Classification = 'High Risk' AND Delay_Probability > :delay_thresh) "
            "ORDER BY Current_Temperature_C DESC, Port_Congestion_Level DESC, Delay_Probability DESC"
        )
        cursor = conn.execute(
            text(sql),
            {
                "limit": capped_limit,
                "temp_thresh": float(temp_threshold_c),
                "port_thresh": float(port_congestion_threshold),
                "delay_thresh": float(min_delay_probability),
            },
        )
        cols = list(cursor.keys())
        records = [_normalize_row(cols, row) for row in cursor.fetchall()]

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "status": "ok",
        "source": "FDE_VIEWS.VW_ACTIVE_FLEET",
        "thresholds": {
            "temp_threshold_c": float(temp_threshold_c),
            "port_congestion_threshold": float(port_congestion_threshold),
            "min_delay_probability": float(min_delay_probability),
        },
        "count": len(records),
        "duration_ms": elapsed_ms,
        "records": records,
    }


def get_vehicle_telemetry_history(
    synthetic_vehicle_id: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    radius_deg: float = 0.35,
    limit: int = 20,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve chronological telemetry history and deterministic temperature trend."""
    if not synthetic_vehicle_id and (latitude is None or longitude is None):
        raise ValueError("Provide either synthetic_vehicle_id or both latitude and longitude.")

    cfg = settings or get_settings()
    capped_limit = max(2, min(int(limit), 100))
    started = time.perf_counter()

    with sql_connection("agent", settings=cfg) as conn:
        has_syn = _detect_synthetic_id_columns(conn)
        if synthetic_vehicle_id and has_syn:
            sql = (
                f"SELECT TOP (:limit) {_select_clause(has_syn)} "
                "FROM FDE_VIEWS.VW_ACTIVE_FLEET "
                "WHERE Synthetic_Vehicle_ID = :veh_id "
                "ORDER BY Timestamp ASC"
            )
            cursor = conn.execute(
                text(sql),
                {"limit": capped_limit, "veh_id": synthetic_vehicle_id.strip()},
            )
        elif latitude is not None and longitude is not None:
            lat = float(latitude)
            lon = float(longitude)
            rad = float(radius_deg)
            sql = (
                f"SELECT TOP (:limit) {_select_clause(has_syn)} "
                "FROM FDE_VIEWS.VW_ACTIVE_FLEET "
                "WHERE Latitude BETWEEN :min_lat AND :max_lat "
                "  AND Longitude BETWEEN :min_lon AND :max_lon "
                "ORDER BY Timestamp ASC"
            )
            cursor = conn.execute(
                text(sql),
                {
                    "limit": capped_limit,
                    "min_lat": lat - rad,
                    "max_lat": lat + rad,
                    "min_lon": lon - rad,
                    "max_lon": lon + rad,
                },
            )
        else:
            # Fallback when view lacks Synthetic_Vehicle_ID: scan ordered sample
            sql = (
                f"SELECT TOP 200 {_select_clause(False)} "
                "FROM FDE_VIEWS.VW_ACTIVE_FLEET ORDER BY Timestamp ASC"
            )
            cursor = conn.execute(text(sql))

        cols = list(cursor.keys())
        records = [_normalize_row(cols, row) for row in cursor.fetchall()]

    if synthetic_vehicle_id and not has_syn:
        records = [
            r for r in records if r.get("Synthetic_Vehicle_ID") == synthetic_vehicle_id.strip()
        ][:capped_limit]

    trend = analyze_temperature_trend(records)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "status": "ok",
        "source": "FDE_VIEWS.VW_ACTIVE_FLEET",
        "synthetic_vehicle_id": synthetic_vehicle_id,
        "count": len(records),
        "duration_ms": elapsed_ms,
        "temperature_trend": trend,
        "records": records,
    }


def get_fleet_summary_metrics(settings: Settings | None = None) -> dict[str, Any]:
    """Return aggregate fleet health and risk summary metrics from VW_ACTIVE_FLEET."""
    cfg = settings or get_settings()
    started = time.perf_counter()

    sql = """
        SELECT
            COUNT(*) AS Total_Records,
            SUM(CASE WHEN Risk_Classification = 'High Risk' THEN 1 ELSE 0 END) AS High_Risk_Count,
            SUM(CASE WHEN Risk_Classification = 'Moderate Risk' THEN 1 ELSE 0 END) AS Moderate_Risk_Count,
            SUM(CASE WHEN Risk_Classification = 'Low Risk' THEN 1 ELSE 0 END) AS Low_Risk_Count,
            SUM(CASE WHEN Current_Temperature_C > 4.0 THEN 1 ELSE 0 END) AS Temp_Breach_Over_4C_Count,
            SUM(CASE WHEN Current_Temperature_C BETWEEN 2.5 AND 4.0 THEN 1 ELSE 0 END) AS Approaching_Breach_2_5_To_4C_Count,
            SUM(CASE WHEN Current_Temperature_C < 0.0 THEN 1 ELSE 0 END) AS Subzero_Count,
            SUM(CASE WHEN Port_Congestion_Level > 7.0 THEN 1 ELSE 0 END) AS Port_Congestion_Over_7_Count,
            ROUND(AVG(Current_Temperature_C), 2) AS Avg_Temperature_C,
            ROUND(MIN(Current_Temperature_C), 2) AS Min_Temperature_C,
            ROUND(MAX(Current_Temperature_C), 2) AS Max_Temperature_C,
            MIN([Timestamp]) AS Earliest_Timestamp,
            MAX([Timestamp]) AS Latest_Timestamp
        FROM FDE_VIEWS.VW_ACTIVE_FLEET
    """
    with sql_connection("agent", settings=cfg) as conn:
        row = conn.execute(text(sql)).mappings().first()

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    metrics = dict(row) if row else {}
    return {
        "status": "ok",
        "source": "FDE_VIEWS.VW_ACTIVE_FLEET",
        "duration_ms": elapsed_ms,
        "metrics": metrics,
    }


def execute_validated_readonly_query(
    sql_query: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute a strictly validated read-only SELECT/WITH query over VW_ACTIVE_FLEET."""
    validated_sql = validate_readonly_fleet_sql(sql_query)
    cfg = settings or get_settings()
    max_rows = cfg.sql_max_rows
    started = time.perf_counter()

    with sql_connection("agent", settings=cfg) as conn:
        cursor = conn.execute(text(validated_sql))
        columns = list(cursor.keys())
        rows = cursor.fetchmany(max_rows + 1)

    truncated = len(rows) > max_rows
    display_rows = rows[:max_rows]
    records = [dict(zip(columns, row)) for row in display_rows]
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return {
        "status": "ok",
        "source": "FDE_VIEWS.VW_ACTIVE_FLEET",
        "columns": columns,
        "count": len(records),
        "truncated": truncated,
        "max_rows": max_rows,
        "duration_ms": elapsed_ms,
        "records": records,
    }

# Summary -> This file is not itself an MCP server.
# It is the service/business-logic layer that an MCP server can call.
# This page is your Fleet Data Service — it turns raw SQL telemetry into useful 
# application-level capabilities: searching, filtering, historical analysis and 
# aggregate metrics.
# The MCP server will act as the communication layer on top of it. 
# The LLM won't need to know how SQL queries, hashes or temperature calculations 
# work internally; it will simply request the capability it needs.

# How this file is used in the application:
#
# User
#   -> asks a question, e.g. "Find at-risk shipments near these coordinates."
#
# LangGraph Agent
#   -> interprets the request and decides which fleet-data capability is needed.
#
# Fleet Data MCP Server
#   -> exposes selected functions from this file as MCP tools.
#   -> for example, an MCP tool can call get_at_risk_shipments() or
#      query_fleet_near_location(...).
#
# Fleet Data Service (this file)
#   -> validates inputs, builds parameterized SQL queries, retrieves telemetry,
#      normalizes records, calculates trends, and prepares structured results.
#
# db.py
#   -> sql_connection("agent") supplies a database connection using the
#      restricted agent credentials.
#
# SQL Server
#   -> the queries read from FDE_VIEWS.VW_ACTIVE_FLEET.
#
# Results travel back up the same path:
# SQL Server -> this service file -> Fleet Data MCP Server -> LangGraph Agent
# -> LLM formulates an explanation for the user.
#
# Example request flow:
# 1. User asks for shipments exceeding risk thresholds.
# 2. LangGraph selects the corresponding MCP tool.
# 3. The MCP tool calls get_at_risk_shipments() in this file.
# 4. get_at_risk_shipments() queries VW_ACTIVE_FLEET through db.py.
# 5. This file returns structured records and metadata.
# 6. The MCP server returns that result to LangGraph.
# 7. The LLM explains the findings in natural language.
#
# Responsibility boundaries:
# - This file retrieves and processes fleet data; it does not orchestrate the
#   agent or implement the MCP protocol.
# - The MCP server is the communication interface that exposes these functions.
# - LangGraph coordinates the agent's workflow and tool calls.
# - The LLM interprets the request and explains the returned information.


