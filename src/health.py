"""System health checks for configuration, SQL Server, Pinecone, and MCP servers."""

# This files checks that all the Components of the system 
# are configured and functioning properly

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings
from src.db import dispose_engines, resolve_odbc_driver, sql_connection
from src.embeddings import get_embedding_spec
from src.mcp_client import MCP_SERVER_REGISTRY, MCPClientManager

# this checks whether the application has the essential config. it needs
def check_configuration(settings: Settings) -> dict[str, Any]:
    """Verify required runtime settings are populated (never exposes secret values)."""
    missing: list[str] = []
    if not settings.sql_agent_password or not settings.sql_agent_password.get_secret_value():
        missing.append("SQL_AGENT_PASSWORD")
    if not settings.pinecone_api_key or not settings.pinecone_api_key.get_secret_value():
        missing.append("PINECONE_API_KEY")
    if settings.normalized_agent_llm == "NVIDIA":
        if not settings.nvidia_api_key or not settings.nvidia_api_key.get_secret_value():
            missing.append("NVIDIA_API_KEY")

    try:
        driver = resolve_odbc_driver(settings.sql_odbc_driver)
    except Exception as exc:
        driver = f"MISSING ({exc})"

    return {
        "status": "ok" if not missing and not driver.startswith("MISSING") else "error",
        "missing_env_vars": missing,
        "agent_llm": settings.normalized_agent_llm,
        "embeddings_mode": settings.normalized_embeddings_model,
        "odbc_driver": driver,
    }

# checks whether Cloud-Chain can communicate with SQL Server 
# using the agent's database credentials
def check_sql_database(settings: Settings) -> dict[str, Any]:
    """Verify read-only agent connectivity against FDE_VIEWS.VW_ACTIVE_FLEET."""
    started = time.perf_counter()
    try:
        with sql_connection("agent", settings=settings) as conn:
            sample = conn.execute(
                text("SELECT COUNT(*) FROM FDE_VIEWS.VW_ACTIVE_FLEET")
            ).scalar()
        return {
            "status": "ok",
            "host": settings.sql_server_host,
            "database": settings.sql_server_database,
            "view_row_count": int(sample or 0),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "error",
            "host": settings.sql_server_host,
            "database": settings.sql_server_database,
            "error": str(exc),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }


def check_pinecone(settings: Settings) -> dict[str, Any]:
    """Verify Pinecone index reachability and vector count without loading local ML weights."""
    started = time.perf_counter()
    api_key = settings.pinecone_api_key.get_secret_value() if settings.pinecone_api_key else ""
    spec = get_embedding_spec(settings)
    if not api_key:
        return {"status": "error", "index_name": spec.index_name, "error": "Missing PINECONE_API_KEY"}

    try:
        from pinecone import Pinecone

        pc = Pinecone(api_key=api_key)
        names = pc.list_indexes().names()
        if spec.index_name not in names:
            return {
                "status": "degraded",
                "index_name": spec.index_name,
                "error": f"Index '{spec.index_name}' does not exist yet; run scripts/ingest_sop_pinecone.py",
                "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }
        stats = pc.Index(spec.index_name).describe_index_stats()
        return {
            "status": "ok",
            "index_name": spec.index_name,
            "total_vectors": int(getattr(stats, "total_vector_count", 0) or 0),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "error",
            "index_name": spec.index_name,
            "error": str(exc),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

# this starts the MCP Server processes and performs tool discovery
def check_mcp_servers(probe_live: bool = False, settings: Settings | None = None) -> dict[str, Any]:
    """Verify configured MCP servers (and optionally execute live stdio tools/list discovery)."""
    registered = list(MCP_SERVER_REGISTRY.keys())
    if not probe_live:
        return {"status": "ok", "registered_servers": registered, "live_probe": False}

    started = time.perf_counter()
    client = MCPClientManager(settings=settings)
    try:
        tools = client.discover_tools(server_names=registered, timeout_sec=15.0)
        return {
            "status": "ok",
            "registered_servers": registered,
            "live_probe": True,
            "discovered_tools_count": len(tools),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "error",
            "registered_servers": registered,
            "live_probe": True,
            "error": str(exc),
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
    finally:
        client.shutdown()


def run_health_checks(
    include_external: bool = True,
    probe_mcp: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run all platform health checks and aggregate overall status."""
    cfg = settings or get_settings()
    checks: dict[str, Any] = {
        "configuration": check_configuration(cfg),
        "mcp_registry": check_mcp_servers(probe_live=probe_mcp, settings=cfg),
    }

    if include_external:
        checks["sql_database"] = check_sql_database(cfg)
        checks["pinecone"] = check_pinecone(cfg)

    statuses = {c.get("status") for c in checks.values()}
    if "error" in statuses:
        overall = "unhealthy" if checks["configuration"]["status"] == "error" else "degraded"
    elif "degraded" in statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return {
        "status": overall,
        "checks": checks,
    }

# How to run it? 
# The file provides a CLI using argparse. uv run python -m src.health
def main() -> int:
    parser = argparse.ArgumentParser(description="Cloud-Chain Platform Health Check")
    parser.add_argument("--config-only", action="store_true", help="Skip external SQL/Pinecone network probes")
    parser.add_argument("--probe-mcp", action="store_true", help="Spawn MCP stdio servers to verify tools/list")
    args = parser.parse_args()

    try:
        report = run_health_checks(
            include_external=not args.config_only,
            probe_mcp=args.probe_mcp,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["status"] in {"healthy", "degraded"} else 1
    finally:
        dispose_engines()


if __name__ == "__main__":
    raise SystemExit(main())


# Summary : Now you have a central diagnostic module that can check their 
# availability and report the overall state.