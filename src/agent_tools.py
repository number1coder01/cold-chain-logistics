"""Core enterprise tools for telemetry queries, corridor weather, and SOP retrieval."""

from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path

import requests
from langchain_core.tools import tool
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.db import dispose_engines, sql_connection
from src.embeddings import get_vector_store
from src.sql_guard import SQLValidationError, validate_readonly_fleet_sql

logger = logging.getLogger(__name__)

_OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


# ==========================================
# 1. ENVIRONMENT & DYNAMIC INDEX ATTACHMENT
# ==========================================
# THIS IS SPECIFICALLY FOR THE STREAMLIT 
# RETURNS THE LOADED MODEL so that if smth is alr 
# present in the cache rerun will not be happening
# We wrap the inner call with st.cache_resource dynamically 
# if streamlit ui.py is running then streamlit 
# runtime will be active then this try exception will work
# (Implemented lazily in src/embeddings.py via get_vector_store / _load_huggingface_embeddings.)


def _validate_coordinates(latitude: float, longitude: float) -> tuple[float, float]:
    """Validate finite GPS coordinates within WGS84 bounds."""
    lat = float(latitude)
    lon = float(longitude)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("Latitude and longitude must be finite numbers.")
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude {lat} out of valid range [-90.0, 90.0].")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude {lon} out of valid range [-180.0, 180.0].")
    return lat, lon


# ==========================================
# 2. CORE FDE AGENT TOOLS
# ==========================================
@tool
def query_telemetry_db(sql_query: str) -> str:
    """
    Executes a read-only SQL SELECT/WITH query against the FDE_VIEWS.VW_ACTIVE_FLEET view.
    Columns available:
    Synthetic_Shipment_ID, Synthetic_Vehicle_ID, Timestamp, Latitude, Longitude,
    Current_Temperature_C, Cargo_Condition_Code, Risk_Classification,
    Delay_Probability, Port_Congestion_Level, Route_Risk_Index.
    Note: Synthetic_Shipment_ID (SYN-SHP-*) and Synthetic_Vehicle_ID (SYN-VEH-*) are
    synthetic identifiers derived from telemetry rows, not native carrier IDs.
    Always write standard T-SQL queries.
    """
    try:
        validated_sql = validate_readonly_fleet_sql(sql_query)
    except SQLValidationError as exc:
        logger.warning("Blocked unsafe SQL query: %s", exc)
        return str(exc)

    cfg = get_settings()
    max_rows = cfg.sql_max_rows
    started = time.perf_counter()

    try:
        with sql_connection("agent", settings=cfg) as conn:
            cursor = conn.execute(text(validated_sql))
            columns = list(cursor.keys())
            rows = cursor.fetchmany(max_rows + 1)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info("Executed read-only telemetry query in %.1f ms (rows=%d)", elapsed_ms, min(len(rows), max_rows))

            if not rows:
                return "No records matched the query criteria."

            truncated = len(rows) > max_rows
            display_rows = rows[:max_rows]

            formatted_output = f"COLUMNS: {', '.join(columns)}\n"
            for row in display_rows:
                formatted_output += str(tuple(row)) + "\n"

            if truncated:
                formatted_output += (
                    f"[TRUNCATED: Showing first {max_rows} matching rows. "
                    "Use TOP, WHERE filters, or aggregation for narrower results.]\n"
                )

            return formatted_output
    except ValueError as exc:
        logger.error("Telemetry DB configuration error: %s", exc)
        return f"Configuration Error: {exc}"
    except Exception as exc:
        logger.exception("Telemetry DB query execution failed")
        return f"Database Error: {exc}"


@tool
def fetch_corridor_conditions(latitude: float, longitude: float) -> str:
    """
    Fetches live external weather conditions from Open-Meteo for GPS coordinates.
    Distinguishes observed weather measurements from weather-derived transit advisories;
    actual port congestion must be checked in VW_ACTIVE_FLEET (Port_Congestion_Level).
    """
    try:
        lat, lon = _validate_coordinates(latitude, longitude)
    except (TypeError, ValueError) as exc:
        return f"Input Validation Error: {exc}"

    cfg = get_settings()
    max_retries = cfg.weather_api_max_retries
    params = {
        "latitude": lat,
        "longitude": lon,
        "current_weather": "true",
    }

    last_error: Exception | None = None
    started = time.perf_counter()

    for attempt in range(max_retries + 1):
        try:
            response = requests.get(
                _OPEN_METEO_URL,
                params=params,
                timeout=cfg.weather_api_timeout_sec,
            )
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                backoff_sec = 0.5 * (2**attempt)
                logger.warning(
                    "Open-Meteo transient status %s (attempt %d/%d); retrying in %.1fs",
                    response.status_code,
                    attempt + 1,
                    max_retries + 1,
                    backoff_sec,
                )
                time.sleep(backoff_sec)
                continue

            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or "current_weather" not in data:
                return "Corridor API Error: Malformed payload missing 'current_weather'."

            payload = data.get("current_weather") or {}
            temp = payload.get("temperature", "N/A")
            wind = payload.get("windspeed", 0.0)
            weather_code = payload.get("weathercode", "N/A")

            try:
                wind_val = float(wind)
            except (TypeError, ValueError):
                wind_val = 0.0

            advisory_status = (
                "Elevated Weather Advisory (High Wind)" if wind_val > 25.0
                else "Moderate Wind Advisory" if wind_val > 10.0
                else "Weather Normal"
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info("Fetched Open-Meteo weather in %.1f ms for (%.4f, %.4f)", elapsed_ms, lat, lon)

            return (
                "--- LIVE WEATHER & CORRIDOR ADVISORY ---\n"
                f"Target GPS: {lat}, {lon}\n"
                f"Observed Weather (Open-Meteo): External Temp={temp}°C | Wind Speed={wind} km/h | WMO Code={weather_code}\n"
                f"Weather-Derived Transit Advisory (Heuristic): {advisory_status}\n"
                "Note: Open-Meteo provides observed weather only; live port/road traffic is not integrated "
                "(read Port_Congestion_Level from VW_ACTIVE_FLEET for port congestion).\n"
                "----------------------------------------"
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                backoff_sec = 0.5 * (2**attempt)
                logger.warning(
                    "Open-Meteo request failed (%s), attempt %d/%d; retrying in %.1fs",
                    exc,
                    attempt + 1,
                    max_retries + 1,
                    backoff_sec,
                )
                time.sleep(backoff_sec)
                continue
        except ValueError as exc:
            return f"Corridor API Error: Invalid JSON response ({exc})"

    return f"Corridor API Communication Failure: {last_error}"


@tool
def search_compliance_sop(query: str) -> str:
    """
    Searches enterprise Standard Operating Procedures (SOPs) indexed in Pinecone.
    Returns matching clauses with document source metadata and similarity scores.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return "Input Validation Error: SOP search query must not be empty."

    cfg = get_settings()
    started = time.perf_counter()

    try:
        vector_store = get_vector_store(cfg)
        scored_docs = vector_store.similarity_search_with_score(cleaned_query, k=cfg.sop_top_k)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info("Pinecone SOP search completed in %.1f ms (matches=%d)", elapsed_ms, len(scored_docs))

        if not scored_docs:
            return "No matching compliance clauses found."

        sections: list[str] = []
        for doc, score in scored_docs:
            meta = doc.metadata or {}
            header_parts = [
                meta.get("Header_1"),
                meta.get("Header_2"),
                meta.get("Header_3"),
            ]
            section_label = " > ".join(part for part in header_parts if part)
            loc_parts = [
                f"Source: {meta.get('source_file', 'SOP')}",
                f"Format: {meta.get('file_format', 'RAW')}",
                f"Score: {score:.4f}",
            ]
            if section_label:
                loc_parts.append(f"Section: {section_label}")
            if "page_number" in meta:
                loc_parts.append(f"Page: {meta['page_number']}")
            if "row_index" in meta:
                loc_parts.append(f"Row: {meta['row_index']}")

            sections.append(f"[{' | '.join(loc_parts)}]\n{doc.page_content}")

        formatted_context = "\n\n".join(sections)
        return f"--- COMPLIANCE SOP CONTEXT ---\n{formatted_context}\n------------------------------"
    except Exception as exc:
        logger.exception("SOP vector retrieval failed")
        return f"Vector Store Retrieval Error: {exc}"


# ==========================================
# 3. LOCAL VERIFICATION
# ==========================================
if __name__ == "__main__":
    try:
        print("\n--- Testing Tool 1: SQL Telemetry View ---")
        print(
            query_telemetry_db.invoke(
                "SELECT TOP 2 Synthetic_Shipment_ID, Latitude, Longitude, Current_Temperature_C FROM FDE_VIEWS.VW_ACTIVE_FLEET"
            )
        )

        print("\n--- Testing Tool 2: Live Corridor API ---")
        print(fetch_corridor_conditions.invoke({"latitude": 33.77, "longitude": -118.19}))

        print("\n--- Testing Tool 3: Pinecone Vector Retrieval ---")
        print(search_compliance_sop.invoke("What are the temperature rules for fresh perishables?"))
    finally:
        dispose_engines()
