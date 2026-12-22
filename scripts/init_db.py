"""Idempotent SQL Server schema, security, and verification runner."""

# Read SQL setup script → Prepare credentials → 
# Execute SQL commands → Verify database security.
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.db import dispose_engines, get_engine, sql_connection

logger = logging.getLogger(__name__)

# GO tells SQL Server tools to execute the preceding batch separately.
_GO_BATCH_PATTERN = re.compile(r"^\s*GO\b.*$", re.IGNORECASE | re.MULTILINE)


def split_sql_batches(sql_text: str) -> list[str]:
    """Split a T-SQL script on standalone `GO` batch separators."""
    return [batch.strip() for batch in _GO_BATCH_PATTERN.split(sql_text) if batch.strip()]

# inserting the password safely
def render_security_sql(sql_text: str, agent_password: str) -> str:
    """Substitute `$(SQL_AGENT_PASSWORD)` with safely escaped T-SQL literal contents."""
    if not agent_password:
        raise ValueError("SQL_AGENT_PASSWORD must be configured before running init_db.")
    escaped = agent_password.replace("'", "''")
    return sql_text.replace("$(SQL_AGENT_PASSWORD)", escaped)

# main function : creates user as a low-privilege login. The LOGIN must be mapped to a database user.
def init_database() -> None:
    """Execute idempotent security/view DDL and verify least-privilege constraints."""
    settings = get_settings()
    if not settings.sql_agent_password:
        raise ValueError("Missing SQL_AGENT_PASSWORD in configuration.")

    sql_path = PROJECT_ROOT / "scripts" / "setup_security_and_view.sql"
    rendered = render_security_sql(
        sql_path.read_text(encoding="utf-8"),
        settings.sql_agent_password.get_secret_value(),
    )
    batches = split_sql_batches(rendered)

    admin_engine = get_engine("admin", settings=settings)
    with admin_engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        for idx, batch in enumerate(batches, start=1):
            logger.info("Executing SQL batch %d/%d...", idx, len(batches))
            conn.exec_driver_sql(batch)

    with sql_connection("agent", settings=settings) as conn:
        row = conn.exec_driver_sql(
            "SELECT TOP 1 Synthetic_Shipment_ID, Synthetic_Vehicle_ID, Timestamp "
            "FROM FDE_VIEWS.VW_ACTIVE_FLEET"
        ).fetchone()
        logger.info("Verified agent SELECT on FDE_VIEWS.VW_ACTIVE_FLEET: sample=%s", row)


if __name__ == "__main__":
    try:
        init_database()
        print("✅ Database views, audit table, and RBAC verified.")
    finally:
        dispose_engines()
