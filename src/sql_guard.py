"""Strict validation guardrails for read-only T-SQL queries over VW_ACTIVE_FLEET."""
# from __future__ import annotations - 
# this allows us to use type hints like list[str] without 
# importing List from typing, but it's not needed in Python 3.9+
from __future__ import annotations

import re

# The LLM proposes SQL → This validator checks it → Only approved queries proceed to execution.
class SQLValidationError(ValueError):
    """Raised when a SQL query violates read-only or allowlist security policies."""


_ALLOWED_VIEW_PATTERN = re.compile(
    r"\b(?:FDE_VIEWS\.)?VW_ACTIVE_FLEET\b",
    re.IGNORECASE,
)

_FORBIDDEN_KEYWORDS_PATTERN = re.compile(
    r"\b(?:"
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|REPLACE|"
    r"EXEC|EXECUTE|CALL|GRANT|DENY|REVOKE|BACKUP|RESTORE|SHUTDOWN|"
    r"DBCC|WAITFOR|OPENROWSET|OPENDATASOURCE|OPENQUERY|BULK|"
    r"RECONFIGURE|KILL|USE"
    r")\b",
    re.IGNORECASE,
)

_SELECT_INTO_PATTERN = re.compile(r"\bINTO\b", re.IGNORECASE)

_FORBIDDEN_OBJECTS_PATTERN = re.compile(
    r"(?:"
    r"\b(?:dbo|sys|master|msdb|tempdb|model)\s*\."
    r"|\bINFORMATION_SCHEMA\s*\."
    r"|\bTBL_SC_FLEET_HIST_RAW\b"
    r"|\bAgentAuditLog\b"
    r"|\bOperationalInterventions\b"
    r"|\b(?:xp_|sp_)[a-zA-Z0-9_]+"
    r")",
    re.IGNORECASE,
)

_FROM_OR_JOIN_TARGET_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-zA-Z0-9_\[\]\.]+)",
    re.IGNORECASE,
)

# If you simply search for forbidden keywords, 
# you'll detect DELETE and incorrectly reject the query; even a 
# SELECT query with Status = 'DELETE'. But DELETE here is just a 
# string value, not a SQL command. So this function scans the SQL character by character.
def _strip_single_quoted_literals(sql: str) -> tuple[str, bool]:
    """Replace single-quoted string literals with placeholders and detect unclosed quotes.

    Returns `(masked_sql, has_unclosed_quote)`.
    """
    out: list[str] = []
    in_quote = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            if not in_quote:
                in_quote = True
                out.append("'")
            elif i + 1 < n and sql[i + 1] == "'":
                # Escaped single quote '' inside literal
                i += 1
            else:
                in_quote = False
                out.append("'")
        elif not in_quote:
            out.append(ch)
        i += 1
    return "".join(out), in_quote

# main function
def validate_readonly_fleet_sql(sql_query: str) -> str:
    """Validate that `sql_query` is a single read-only query targeting VW_ACTIVE_FLEET.

    Rejects stacked statements, SQL comments, DML/DDL keywords, system schemas,
    and unauthorized tables/views while permitting read-only SELECT and WITH CTE queries.
    """
    if not isinstance(sql_query, str) or not sql_query.strip():
        raise SQLValidationError("SQL query must be a non-empty string.")

    cleaned = sql_query.strip()
    masked, unclosed_quote = _strip_single_quoted_literals(cleaned)
    if unclosed_quote:
        raise SQLValidationError("Malformed SQL: unclosed string literal detected.")

    if "--" in masked or "/*" in masked or "*/" in masked:
        raise SQLValidationError("SECURITY BLOCK: SQL comments are not permitted.")

    if ";" in masked:
        raise SQLValidationError(
            "SECURITY BLOCK: Multi-statement queries or semicolons are not permitted."
        )

    upper_head = masked.lstrip().upper()
    if not (upper_head.startswith("SELECT") or upper_head.startswith("WITH")):
        raise SQLValidationError(
            "SECURITY BLOCK: Only single-statement SELECT or WITH (CTE) queries are authorized."
        )

    forbidden_kw = _FORBIDDEN_KEYWORDS_PATTERN.search(masked)
    if forbidden_kw:
        raise SQLValidationError(
            f"SECURITY BLOCK: Forbidden SQL keyword '{forbidden_kw.group(0).upper()}' detected."
        )

    if _SELECT_INTO_PATTERN.search(masked):
        raise SQLValidationError("SECURITY BLOCK: SELECT INTO statements are not permitted.")

    forbidden_obj = _FORBIDDEN_OBJECTS_PATTERN.search(masked)
    if forbidden_obj:
        raise SQLValidationError(
            f"SECURITY BLOCK: Access to restricted object '{forbidden_obj.group(0)}' is denied."
        )

    # Verify every FROM/JOIN target (excluding CTE aliases introduced by WITH <name> AS)
    # A CTE (Common Table Expression) lets you create a temporary named 
    # result set within a query.
    cte_names = {
        m.group(1).strip("[]").lower()
        for m in re.finditer(r"(?:\bWITH|,)\s*([a-zA-Z0-9_\[\]]+)\s+AS\s*\(", masked, re.IGNORECASE)
    }
    targets = [
        m.group(1).strip()
        for m in _FROM_OR_JOIN_TARGET_PATTERN.finditer(masked)
    ]

    if not targets:
        raise SQLValidationError(
            "SECURITY BLOCK: Query must read from FDE_VIEWS.VW_ACTIVE_FLEET."
        )

    saw_allowed_view = False
    for target in targets:
        normalized_target = target.replace("[", "").replace("]", "").lower()
        if normalized_target in cte_names:
            continue
        if normalized_target in ("fde_views.vw_active_fleet", "vw_active_fleet"):
            saw_allowed_view = True
            continue
        raise SQLValidationError(
            f"SECURITY BLOCK: Unauthorized table/view reference '{target}'. "
            "Only FDE_VIEWS.VW_ACTIVE_FLEET is permitted."
        )

    if not saw_allowed_view and not _ALLOWED_VIEW_PATTERN.search(masked):
        raise SQLValidationError(
            "SECURITY BLOCK: Query must reference FDE_VIEWS.VW_ACTIVE_FLEET."
        )

    # Disallow implicit comma-joins (FROM table1, table2) outside parentheses
    from_clause_match = re.search(
        r"\bFROM\b(?P<body>.*?)(?:\bWHERE\b|\bGROUP\s+BY\b|\bHAVING\b|\bORDER\s+BY\b|\bUNION\b|\bEXCEPT\b|\bINTERSECT\b|$)",
        masked,
        re.IGNORECASE | re.DOTALL,
    )
    if from_clause_match:
        depth = 0
        for ch in from_clause_match.group("body"):
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                raise SQLValidationError(
                    "SECURITY BLOCK: Comma-separated joins in FROM clause are not permitted."
                )

    return cleaned
