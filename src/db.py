"""Centralized SQL Server connection management and ODBC driver detection."""

# config.py has the db credentials and settings
# and this file tells how do i connect to the db efficiently and safely 
from __future__ import annotations

import atexit
import logging
import urllib.parse
from contextlib import contextmanager
from typing import Iterator, Literal, Sequence

import pyodbc
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection, Engine

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

DbRole = Literal["agent", "admin"]

PREFERRED_ODBC_DRIVERS: tuple[str, ...] = (
    "ODBC Driver 18 for SQL Server",
    "ODBC Driver 17 for SQL Server",
    "ODBC Driver 13 for SQL Server",
    "SQL Server",
)

_ENGINE_CACHE: dict[tuple[str, str, int, str, str, str], Engine] = {}

# automatic driver detection
def resolve_odbc_driver(
    preferred: str | None = None,
    installed_drivers: Sequence[str] | None = None,
) -> str:
    """Select an available Microsoft SQL Server ODBC driver.

    Respects `preferred` when installed. If `preferred` is unset or missing from
    installed drivers, selects the newest supported driver installed on the host.
    """
    drivers = list(pyodbc.drivers()) if installed_drivers is None else list(installed_drivers)
    cleaned_preferred = preferred.strip() if preferred else ""

    if cleaned_preferred:
        if not drivers or cleaned_preferred in drivers:
            return cleaned_preferred
        logger.warning(
            "Configured ODBC driver '%s' not found in installed drivers %s; auto-detecting fallback.",
            cleaned_preferred,
            drivers,
        )

    for candidate in PREFERRED_ODBC_DRIVERS:
        if candidate in drivers:
            return candidate

    for candidate in drivers:
        if "sql server" in candidate.lower():
            return candidate

    raise RuntimeError(
        "No Microsoft SQL Server ODBC driver is installed on this host. "
        f"Available drivers: {drivers}"
    )

# separate database permissions -> for 2 roles [admin and agent]
def _get_role_credentials(role: DbRole, settings: Settings) -> tuple[str, str]:
    """Return validated `(username, password)` for the requested DB role."""
    if role == "admin":
        user = (settings.sql_admin_user or "").strip()
        secret = settings.sql_admin_password
        password = secret.get_secret_value() if secret else ""
        if not user or not password:
            raise ValueError("Missing SQL_ADMIN_USER or SQL_ADMIN_PASSWORD configuration.")
        return user, password

    if role == "agent":
        user = (settings.sql_agent_user or "").strip()
        secret = settings.sql_agent_password
        password = secret.get_secret_value() if secret else ""
        if not user or not password:
            raise ValueError("Missing SQL_AGENT_USER or SQL_AGENT_PASSWORD configuration.")
        return user, password

    raise ValueError(f"Unsupported database role: {role}")

# for constructing the connection string
def build_odbc_connection_string(
    role: DbRole,
    settings: Settings | None = None,
    driver: str | None = None,
    installed_drivers: Sequence[str] | None = None,
) -> str:
    """Build a parameterized ODBC connection string for SQL Server without logging secrets."""
    cfg = settings or get_settings()
    user, password = _get_role_credentials(role, cfg)
    selected_driver = resolve_odbc_driver(driver or cfg.sql_odbc_driver, installed_drivers)

    return (
        f"DRIVER={{{selected_driver}}};"
        f"SERVER={cfg.sql_server_host},{cfg.sql_server_port};"
        f"DATABASE={cfg.sql_server_database};"
        f"UID={user};"
        f"PWD={{{password.replace('}', '}}')}}};"
        f"Encrypt={cfg.sql_encrypt};"
        f"TrustServerCertificate={cfg.sql_trust_server_cert};"
        f"Connection Timeout={cfg.sql_connection_timeout_sec};"
    )

# SQLAlchemy -> i) Engine: Manages db connectivity and a connection pool -> similar to cache[stores all the connections]
# ii) Connection : An actual active connection used to execute SQL statements 
def get_engine(role: DbRole, settings: Settings | None = None) -> Engine:
    """Return a pooled SQLAlchemy Engine for the given DB role."""
    cfg = settings or get_settings()
    user, _ = _get_role_credentials(role, cfg)
    selected_driver = resolve_odbc_driver(cfg.sql_odbc_driver)
    cache_key = (
        role,
        cfg.sql_server_host,
        cfg.sql_server_port,
        cfg.sql_server_database,
        user,
        selected_driver,
    )

    engine = _ENGINE_CACHE.get(cache_key)
    if engine is None:
        conn_str = build_odbc_connection_string(role=role, settings=cfg, driver=selected_driver)
        params = urllib.parse.quote_plus(conn_str)
        engine = create_engine(
            f"mssql+pyodbc:///?odbc_connect={params}",
            pool_pre_ping=True,
            pool_recycle=1800,
        )
        _ENGINE_CACHE[cache_key] = engine
        logger.debug(
            "Initialized SQLAlchemy engine for role=%s host=%s:%s db=%s driver=%s",
            role,
            cfg.sql_server_host,
            cfg.sql_server_port,
            cfg.sql_server_database,
            selected_driver,
        )
    return engine

# This is how other parts of Cloud-Chain should obtain active database connections.
@contextmanager
def sql_connection(role: DbRole, settings: Settings | None = None) -> Iterator[Connection]:
    """Context manager yielding an active SQLAlchemy connection and closing it cleanly."""
    engine = get_engine(role=role, settings=settings)
    with engine.connect() as conn:
        yield conn

# This disposes all cached engines and clears the dictionary
def dispose_engines() -> None:
    """Dispose all cached SQLAlchemy engines safely."""
    for engine in list(_ENGINE_CACHE.values()):
        try:
            engine.dispose()
        except Exception:
            logger.exception("Failed to dispose SQLAlchemy engine")
    _ENGINE_CACHE.clear()


atexit.register(dispose_engines)
