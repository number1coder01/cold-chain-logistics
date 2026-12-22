"""Offline unit tests for agent tools, retries, prompt injection, and LangGraph flow."""

from __future__ import annotations

import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import requests
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.agent_tools as agent_tools
from src.config import Settings
from src.orchestrator import build_agent_graph, load_system_prompt


class _FakeToolBoundLLM:
    """Deterministic chat model fake tracking observed prompts and returning scripted AIMessages."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools: list[Any]) -> "_FakeToolBoundLLM":
        self.bound_tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


class TestAgentToolsOffline(unittest.TestCase):
    """Tests tool input validation, retries, truncation, and failure handling without external I/O."""

    def test_query_telemetry_db_blocks_unsafe_sql_before_db(self) -> None:
        with patch("src.agent_tools.sql_connection") as mock_conn:
            out = agent_tools.query_telemetry_db.invoke("DROP TABLE dbo.TBL_SC_FLEET_HIST_RAW")
            self.assertIn("SECURITY BLOCK", out)
            mock_conn.assert_not_called()

    def test_query_telemetry_db_returns_rows_and_truncation_notice(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(_env_file=None, sql_max_rows=2, sql_agent_password="fake")

        fake_cursor = MagicMock()
        fake_cursor.keys.return_value = ["Synthetic_Shipment_ID", "Current_Temperature_C"]
        fake_cursor.fetchmany.return_value = [
            ("SYN-SHP-1", 5.2),
            ("SYN-SHP-2", 6.1),
            ("SYN-SHP-3", 7.4),
        ]
        fake_conn = MagicMock()
        fake_conn.execute.return_value = fake_cursor

        @contextmanager
        def _fake_sql_conn(*_args: Any, **_kwargs: Any):
            yield fake_conn

        with patch("src.agent_tools.get_settings", return_value=cfg), \
             patch("src.agent_tools.sql_connection", side_effect=_fake_sql_conn):
            out = agent_tools.query_telemetry_db.invoke(
                "SELECT Synthetic_Shipment_ID, Current_Temperature_C FROM FDE_VIEWS.VW_ACTIVE_FLEET"
            )

        self.assertIn("COLUMNS: Synthetic_Shipment_ID, Current_Temperature_C", out)
        self.assertIn("SYN-SHP-1", out)
        self.assertIn("SYN-SHP-2", out)
        self.assertNotIn("SYN-SHP-3", out)
        self.assertIn("[TRUNCATED: Showing first 2 matching rows.", out)

    def test_fetch_corridor_conditions_validates_coordinates(self) -> None:
        out_lat = agent_tools.fetch_corridor_conditions.invoke({"latitude": 95.0, "longitude": -118.1})
        out_lon = agent_tools.fetch_corridor_conditions.invoke({"latitude": 33.8, "longitude": 190.0})
        self.assertIn("Input Validation Error", out_lat)
        self.assertIn("Input Validation Error", out_lon)

    def test_fetch_corridor_conditions_retries_503_then_succeeds(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(_env_file=None, weather_api_max_retries=2, weather_api_timeout_sec=2.0)

        resp_503 = MagicMock(status_code=503)
        resp_200 = MagicMock(status_code=200)
        resp_200.json.return_value = {
            "current_weather": {"temperature": 21.4, "windspeed": 8.2, "weathercode": 1}
        }

        with patch("src.agent_tools.get_settings", return_value=cfg), \
             patch("src.agent_tools.time.sleep") as mock_sleep, \
             patch("src.agent_tools.requests.get", side_effect=[resp_503, resp_200]) as mock_get:
            out = agent_tools.fetch_corridor_conditions.invoke({"latitude": 33.8, "longitude": -118.1})

        self.assertEqual(mock_get.call_count, 2)
        mock_sleep.assert_called_once()
        self.assertIn("Observed Weather (Open-Meteo): External Temp=21.4°C", out)
        self.assertIn("Weather-Derived Transit Advisory (Heuristic):", out)
        self.assertIn("live port/road traffic is not integrated", out)

    def test_fetch_corridor_conditions_handles_persistent_network_failure(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = Settings(_env_file=None, weather_api_max_retries=1, weather_api_timeout_sec=1.0)

        with patch("src.agent_tools.get_settings", return_value=cfg), \
             patch("src.agent_tools.time.sleep"), \
             patch("src.agent_tools.requests.get", side_effect=requests.Timeout("timed out")):
            out = agent_tools.fetch_corridor_conditions.invoke({"latitude": 33.8, "longitude": -118.1})

        self.assertIn("Corridor API Communication Failure:", out)

    def test_search_compliance_sop_validates_empty_and_formats_scores(self) -> None:
        self.assertIn("Input Validation Error", agent_tools.search_compliance_sop.invoke("   "))

        mock_store = MagicMock()
        mock_store.similarity_search_with_score.return_value = [
            (
                Document(
                    page_content="Fresh Perishables must stay between 0.0C and 4.0C.",
                    metadata={
                        "source_file": "Cold_Chain_Incident_SOP_v2.md",
                        "file_format": "MD",
                        "Header_1": "SOP",
                        "Header_2": "1. Temperature Control",
                    },
                ),
                0.9123,
            )
        ]

        with patch("src.agent_tools.get_vector_store", return_value=mock_store):
            out = agent_tools.search_compliance_sop.invoke("perishable temperature limits")

        self.assertIn("Source: Cold_Chain_Incident_SOP_v2.md", out)
        self.assertIn("Score: 0.9123", out)
        self.assertIn("Section: SOP > 1. Temperature Control", out)
        self.assertIn("0.0C and 4.0C", out)


class TestOrchestratorGraph(unittest.TestCase):
    """Tests LangGraph system prompt injection, tool loop, and checkpoint memory."""

    def test_graph_injects_system_prompt_and_executes_tool_loop(self) -> None:
        fake_llm = _FakeToolBoundLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_compliance_sop",
                            "args": {"query": "fresh perishables"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Fresh perishables must stay between 0.0C and 4.0C."),
                AIMessage(content="Reminder: 0.0C to 4.0C."),
            ]
        )

        mock_store = MagicMock()
        mock_store.similarity_search_with_score.return_value = [
            (
                Document(
                    page_content="Fresh Perishables: 0.0C to 4.0C.",
                    metadata={"source_file": "Cold_Chain_Incident_SOP_v2.md", "file_format": "MD"},
                ),
                0.95,
            )
        ]

        graph = build_agent_graph(
            llm=fake_llm,
            checkpointer=MemorySaver(),
            system_prompt="TEST SYSTEM PROMPT",
        )
        config = {"configurable": {"thread_id": "test_thread_1"}}

        with patch("src.agent_tools.get_vector_store", return_value=mock_store):
            res1 = graph.invoke({"messages": [HumanMessage(content="What is the perishable rule?")]}, config=config)
            res2 = graph.invoke({"messages": [HumanMessage(content="Repeat the range.")]}, config=config)

        # System prompt was injected on every LLM call without needing a startup invoke
        self.assertIsInstance(fake_llm.calls[0][0], SystemMessage)
        self.assertEqual(fake_llm.calls[0][0].content, "TEST SYSTEM PROMPT")
        self.assertIsInstance(fake_llm.calls[1][0], SystemMessage)
        self.assertEqual(fake_llm.calls[2][0].content, "TEST SYSTEM PROMPT")

        # Multi-turn history preserved across invokes
        self.assertEqual(res1["messages"][-1].content, "Fresh perishables must stay between 0.0C and 4.0C.")
        self.assertEqual(res2["messages"][-1].content, "Reminder: 0.0C to 4.0C.")
        self.assertGreater(len(fake_llm.calls[2]), len(fake_llm.calls[0]))

    def test_load_system_prompt_reads_prompt_file(self) -> None:
        prompt = load_system_prompt()
        self.assertIn("Synthetic_Shipment_ID", prompt)
        self.assertIn("search_compliance_sop", prompt)


if __name__ == "__main__":
    unittest.main()
