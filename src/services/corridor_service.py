"""External weather corridor service and Pinecone SOP retrieval service."""

# Another Data Service that will equip our MCP server with capabilities to 
# answer user queries about weather conditions along a route and 
# retrieving relevant cold-chain policies (SOPs) from Pinecone.
# i.e. 2 tasks -> 
#   1. Fetching external weather information for a fleet vehicle's location.
#   2. Retrieving relevant cold-chain policies (SOPs) from Pinecone. -> RAG RETRIEVAL PIPELINE

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import requests

from src.config import PROJECT_ROOT, Settings, get_settings
from src.embeddings import get_embedding_spec, get_vector_store

logger = logging.getLogger(__name__)

# external weather API endpoint.
_OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# validating GPS input -> to reject values like nan, infinity etc. 
def validate_coordinates(latitude: float, longitude: float) -> tuple[float, float]:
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

# combining weather and telemetry
def assess_corridor_weather_risk(
    observed_weather: dict[str, Any],
    port_congestion_level: float | None = None,
    route_risk_index: float | None = None,
) -> dict[str, Any]:
    """Correlate live Open-Meteo weather with telemetry congestion/route risk transparently."""
    temp_raw = observed_weather.get("temperature_c")
    wind_raw = observed_weather.get("windspeed_kmh")

    try:
        ambient_temp = float(temp_raw) if temp_raw is not None else None
    except (TypeError, ValueError):
        ambient_temp = None

    try:
        wind_kmh = float(wind_raw) if wind_raw is not None else 0.0
    except (TypeError, ValueError):
        wind_kmh = 0.0

    thermal_strain = (
        "HIGH_AMBIENT_LOAD"
        if ambient_temp is not None and ambient_temp >= 30.0
        else "MODERATE_AMBIENT_LOAD"
        if ambient_temp is not None and ambient_temp >= 22.0
        else "LOW_AMBIENT_LOAD"
    )
    wind_advisory = (
        "Elevated Weather Advisory (High Wind)"
        if wind_kmh > 25.0
        else "Moderate Wind Advisory"
        if wind_kmh > 10.0
        else "Weather Normal"
    )

    corridor_risk = "LOW"
    if (port_congestion_level is not None and port_congestion_level > 7.0) or wind_kmh > 25.0:
        corridor_risk = "HIGH"
    elif (
        (ambient_temp is not None and ambient_temp >= 28.0)
        or (route_risk_index is not None and route_risk_index >= 7.0)
        or wind_kmh > 10.0
    ):
        corridor_risk = "MODERATE"

    return {
        "classification": wind_advisory,
        "thermal_strain_level": thermal_strain,
        "combined_corridor_risk": corridor_risk,
        "heuristic_note": (
            "Weather advisory & thermal strain derived from live Open-Meteo ambient temp/windspeed; "
            "port congestion comes only from telemetry."
        ),
    }


def fetch_corridor_conditions(
    latitude: float,
    longitude: float,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Fetch live weather from Open-Meteo and compute a transparent weather-only advisory."""
    lat, lon = validate_coordinates(latitude, longitude)
    cfg = settings or get_settings()
    max_retries = cfg.weather_api_max_retries
    params = {"latitude": lat, "longitude": lon, "current_weather": "true"}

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
                return {
                    "status": "error",
                    "error": "Malformed Open-Meteo response missing 'current_weather'.",
                }

            payload = data.get("current_weather") or {}
            observed_weather = {
                "temperature_c": payload.get("temperature"),
                "windspeed_kmh": payload.get("windspeed", 0.0),
                "weathercode_wmo": payload.get("weathercode"),
                "observation_time": payload.get("time"),
            }
            advisory = assess_corridor_weather_risk(observed_weather)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {
                "status": "ok",
                "source": "Open-Meteo Forecast API",
                "latitude": lat,
                "longitude": lon,
                "observed_weather": observed_weather,
                "weather_derived_advisory": advisory,
                "port_congestion_note": (
                    "Open-Meteo does not measure port or road congestion; "
                    "read Port_Congestion_Level from fleet-data telemetry."
                ),
                "duration_ms": elapsed_ms,
            }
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
            return {"status": "error", "error": f"Invalid JSON response from Open-Meteo: {exc}"}

    return {"status": "error", "error": f"Corridor API communication failure: {last_error}"}

# improving the SOP search -> embedding ke saath saath keyword matching
# The embedding model might retrieve a semantically relevant chunk, 
# but exact words like fresh produce and temperature are also useful signals.
def _keyword_overlap_boost(query: str, text: str) -> float:
    """Compute lightweight lexical overlap boost in [0.0, 0.15] to assist exact SOP phrase matches."""
    q_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) >= 2}
    if not q_tokens:
        return 0.0
    t_tokens = set(_TOKEN_RE.findall(text.lower()))
    overlap = len(q_tokens & t_tokens) / len(q_tokens)
    return round(min(0.15, overlap * 0.15), 4)


# We ingested documents, split them into chunks, generate embeddings and store those embeddings in Pinecone.
# This function handles the retrieval stage of that pipeline[CORE RAG retrieval function]
def search_compliance_sop(
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve and deduplicate cold-chain SOP clauses from Pinecone with citations and confidence."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("SOP search query must not be empty.")

    cfg = settings or get_settings()
    # Determine retrieval parameters
    k = max(1, min(int(top_k or cfg.sop_top_k), 20))
    threshold = float(cfg.sop_min_score if min_score is None else min_score)
    fetch_k = min(20, max(k * 2, k))
    started = time.perf_counter()

    # Retrieve documents from Pinecone
    vector_store = get_vector_store(cfg)
    scored_docs = vector_store.similarity_search_with_score(cleaned_query, k=fetch_k)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    spec = get_embedding_spec(cfg)
    
    # Deduplicate retrieved content
    candidates: list[dict[str, Any]] = []
    seen_content: set[str] = set()
    for doc, raw_score in scored_docs:
        norm_text = " ".join((doc.page_content or "").split())
        if not norm_text or norm_text in seen_content:
            continue
        seen_content.add(norm_text)
        
        # Extract meta data
        meta = doc.metadata or {}
        headers = [meta.get("Header_1"), meta.get("Header_2"), meta.get("Header_3")]
        section = meta.get("section_path") or " > ".join(str(h) for h in headers if h)
        source_file = meta.get("source_file", "SOP")

        # Construct the combined score
        vec_score = round(float(raw_score), 4)
        lexical_boost = _keyword_overlap_boost(cleaned_query, f"{section} {doc.page_content}")
        combined_score = round(vec_score + lexical_boost, 4)
        confidence = "HIGH" if vec_score >= 0.55 else "MEDIUM" if vec_score >= 0.35 else "LOW"
        # Create a citation so that LLM can refer to the source of the policy it used
        citation = f"{source_file} ({section})" if section else str(source_file)

        candidates.append(
            {
                "source_file": source_file,
                "file_format": meta.get("file_format", "RAW"),
                "section": section or None,
                "citation": citation,
                "page_number": meta.get("page_number"),
                "row_index": meta.get("row_index"),
                "content_hash": meta.get("content_hash"),
                "chunk_sha256": meta.get("chunk_sha256"),
                "score": vec_score,
                "combined_score": combined_score,
                "confidence": confidence,
                "content": doc.page_content,
            }
        )

    candidates.sort(key=lambda item: item["combined_score"], reverse=True)
    filtered = [c for c in candidates if c["score"] >= threshold][:k]

    below_threshold_fallback = False
    if not filtered and candidates:
        filtered = candidates[:k]
        below_threshold_fallback = True

    return {
        "status": "ok",
        "query": cleaned_query,
        "index_name": spec.index_name,
        "embeddings_mode": spec.mode,
        "min_score": threshold,
        "below_threshold_fallback": below_threshold_fallback,
        "count": len(filtered),
        "duration_ms": elapsed_ms,
        "matches": filtered,
    }

# useful for a dashboard showing which SOP documents have been ingested.
def list_sop_sources(
    policy_dir: Path | None = None,
    cache_file: Path | None = None,
) -> dict[str, Any]:
    """List local SOP documents and their MD5 ingestion cache status."""
    active_policy_dir = policy_dir or (PROJECT_ROOT / "data" / "policy")
    active_cache_file = cache_file or (PROJECT_ROOT / "data" / "cache" / "ingestion_hash_cache.json")

    cache_data: dict[str, str] = {}
    if active_cache_file.exists():
        try:
            loaded = json.loads(active_cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_data = loaded
        except Exception:
            cache_data = {}

    sources: list[dict[str, Any]] = []
    if active_policy_dir.exists():
        for file_path in sorted(active_policy_dir.iterdir()):
            if file_path.is_file():
                sources.append(
                    {
                        "file_name": file_path.name,
                        "format": file_path.suffix.lstrip(".").upper(),
                        "size_bytes": file_path.stat().st_size,
                        "indexed_md5": cache_data.get(file_path.name),
                        "is_cached": file_path.name in cache_data,
                    }
                )

    return {
        "status": "ok",
        "policy_directory": str(active_policy_dir),
        "count": len(sources),
        "sources": sources,
    }
