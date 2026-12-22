"""Offline unit tests for P1 core configuration, DB layer, SQL guardrails, and DB DDL helpers."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.init_db import render_security_sql, split_sql_batches
from src.config import Settings
from src.db import (
    _ENGINE_CACHE,
    build_odbc_connection_string,
    dispose_engines,
    resolve_odbc_driver,
)
from src.sql_guard import SQLValidationError, validate_readonly_fleet_sql


class TestConfig(unittest.TestCase):
    """Tests centralized settings loading, aliases, and secret masking."""

    def test_aliases_and_defaults(self) -> None:
        env = {
            "Agent_llm": "ollama",
            "Embeddings_model": "openai",
            "Local_Embedding_Model": "BAAI/bge-small-en",
            "SQL_AGENT_PASSWORD": "super-secret-value",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Settings(_env_file=None)
            self.assertEqual(cfg.normalized_agent_llm, "OLLAMA")
            self.assertEqual(cfg.normalized_embeddings_model, "OPENAI")
            self.assertEqual(cfg.local_embedding_model, "BAAI/bge-small-en")
            self.assertEqual(cfg.active_pinecone_index, "fde-sop-index-openai")
            self.assertNotIn("super-secret-value", repr(cfg))

    def test_uppercase_env_names_take_precedence(self) -> None:
        env = {
            "AGENT_LLM": "nvidia",
            "EMBEDDINGS_MODEL": "local",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Settings(_env_file=None)
            self.assertEqual(cfg.normalized_agent_llm, "NVIDIA")
            self.assertEqual(cfg.normalized_embeddings_model, "LOCAL")
            self.assertEqual(cfg.active_pinecone_index, "fde-sop-index-local")


class TestDatabaseLayer(unittest.TestCase):
    """Tests ODBC driver auto-detection, connection strings, and engine cleanup."""

    def tearDown(self) -> None:
        dispose_engines()

    def test_resolve_odbc_driver_prefers_installed_match(self) -> None:
        drivers = ["SQL Server", "ODBC Driver 17 for SQL Server", "ODBC Driver 18 for SQL Server"]
        self.assertEqual(
            resolve_odbc_driver("ODBC Driver 18 for SQL Server", installed_drivers=drivers),
            "ODBC Driver 18 for SQL Server",
        )

    def test_resolve_odbc_driver_falls_back_when_preferred_missing(self) -> None:
        drivers = ["ODBC Driver 17 for SQL Server", "SQL Server"]
        self.assertEqual(
            resolve_odbc_driver("ODBC Driver 18 for SQL Server", installed_drivers=drivers),
            "ODBC Driver 17 for SQL Server",
        )

    def test_resolve_odbc_driver_raises_when_none_installed(self) -> None:
        with self.assertRaises(RuntimeError):
            resolve_odbc_driver(None, installed_drivers=["PostgreSQL Unicode"])

    def test_build_odbc_connection_string_requires_passwords(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(_env_file=None, sql_admin_user="sa")
            with self.assertRaises(ValueError):
                build_odbc_connection_string("agent", settings=cfg, installed_drivers=["ODBC Driver 18 for SQL Server"])
            with self.assertRaises(ValueError):
                build_odbc_connection_string("admin", settings=cfg, installed_drivers=["ODBC Driver 18 for SQL Server"])

    def test_build_odbc_connection_string_success(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(
                _env_file=None,
                sql_server_host="db.example.local",
                sql_server_port=1433,
                sql_server_database="fleetdb",
                sql_agent_user="USR_FDE_RO",
                sql_agent_password="test-agent-password",
                sql_encrypt="yes",
                sql_trust_server_cert="no",
            )
            conn_str = build_odbc_connection_string(
                "agent",
                settings=cfg,
                installed_drivers=["ODBC Driver 17 for SQL Server"],
            )
            self.assertIn("DRIVER={ODBC Driver 17 for SQL Server};", conn_str)
            self.assertIn("SERVER=db.example.local,1433;", conn_str)
            self.assertIn("DATABASE=fleetdb;", conn_str)
            self.assertIn("Encrypt=yes;TrustServerCertificate=no;", conn_str)

    def test_dispose_engines_clears_cache(self) -> None:
        mock_engine = MagicMock()
        _ENGINE_CACHE[("agent", "localhost", 1433, "master", "USR_FDE_RO", "ODBC Driver 18 for SQL Server")] = mock_engine
        dispose_engines()
        mock_engine.dispose.assert_called_once()
        self.assertEqual(len(_ENGINE_CACHE), 0)


class TestSQLGuard(unittest.TestCase):
    """Tests strict read-only T-SQL validation against FDE_VIEWS.VW_ACTIVE_FLEET."""

    def test_allows_valid_select_and_cte(self) -> None:
        q1 = (
            "SELECT TOP 10 Synthetic_Shipment_ID, Current_Temperature_C "
            "FROM FDE_VIEWS.VW_ACTIVE_FLEET "
            "WHERE Risk_Classification = 'High Risk; drop test' AND Current_Temperature_C > 4.0"
        )
        self.assertEqual(validate_readonly_fleet_sql(q1), q1)

        q2 = (
            "WITH la_fleet AS ("
            "  SELECT Synthetic_Vehicle_ID, Current_Temperature_C "
            "  FROM [FDE_VIEWS].[VW_ACTIVE_FLEET] "
            "  WHERE Latitude BETWEEN 33.0 AND 34.5"
            ") SELECT AVG(Current_Temperature_C) FROM la_fleet"
        )
        self.assertEqual(validate_readonly_fleet_sql(q2), q2)

    def test_blocks_stacked_queries_comments_and_mutations(self) -> None:
        bad_queries = [
            "",
            "SELECT * FROM FDE_VIEWS.VW_ACTIVE_FLEET WHERE Risk_Classification = 'unclosed",
            "SELECT * FROM FDE_VIEWS.VW_ACTIVE_FLEET; DROP TABLE dbo.TBL_SC_FLEET_HIST_RAW",
            "SELECT * FROM FDE_VIEWS.VW_ACTIVE_FLEET -- comment",
            "SELECT /* block */ * FROM FDE_VIEWS.VW_ACTIVE_FLEET",
            "DELETE FROM FDE_VIEWS.VW_ACTIVE_FLEET",
            "SELECT * INTO temp_copy FROM FDE_VIEWS.VW_ACTIVE_FLEET",
            "EXEC xp_cmdshell 'whoami'",
        ]
        for query in bad_queries:
            with self.subTest(query=query):
                with self.assertRaises(SQLValidationError):
                    validate_readonly_fleet_sql(query)

    def test_blocks_restricted_tables_and_comma_joins(self) -> None:
        bad_targets = [
            "SELECT 1",
            "SELECT * FROM dbo.TBL_SC_FLEET_HIST_RAW",
            "SELECT * FROM FDE_VIEWS.AgentAuditLog",
            "SELECT * FROM sys.tables",
            "SELECT * FROM INFORMATION_SCHEMA.COLUMNS",
            "SELECT * FROM FDE_VIEWS.VW_ACTIVE_FLEET, sys.objects",
            "SELECT * FROM FDE_VIEWS.VW_ACTIVE_FLEET a JOIN other_table b ON 1=1",
        ]
        for query in bad_targets:
            with self.subTest(query=query):
                with self.assertRaises(SQLValidationError):
                    validate_readonly_fleet_sql(query)


class TestInitDbHelpers(unittest.TestCase):
    """Tests idempotent SQL script splitting and credential substitution."""

    def test_setup_sql_is_idempotent_and_synthetic_documented(self) -> None:
        sql_path = PROJECT_ROOT / "scripts" / "setup_security_and_view.sql"
        content = sql_path.read_text(encoding="utf-8")
        self.assertIn("$(SQL_AGENT_PASSWORD)", content)
        self.assertIn("CREATE OR ALTER VIEW FDE_VIEWS.VW_ACTIVE_FLEET", content)
        self.assertIn("[Synthetic_Shipment_ID]", content)
        self.assertIn("[Synthetic_Vehicle_ID]", content)
        self.assertIn("FDE_VIEWS.AgentAuditLog", content)

        batches = split_sql_batches(content)
        self.assertGreaterEqual(len(batches), 6)

    def test_render_security_sql_escapes_single_quotes(self) -> None:
        rendered = render_security_sql("PWD='$(SQL_AGENT_PASSWORD)'", "p@ss'word")
        self.assertEqual(rendered, "PWD='p@ss''word'")


if __name__ == "__main__":
    unittest.main()
