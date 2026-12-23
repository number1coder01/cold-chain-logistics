# HIGH-LEVEL PURPOSE:
# This module coordinates the complete dispatcher workflow. It does not implement the
# database, weather API, vector search, or operational persistence itself; it calls the
# service/MCP modules that own those responsibilities and decides what should run next.
#
# Typical incident path: request -> route -> investigate with MCP -> deterministic risk
# checks -> create pending alerts -> pause for human approval -> simulate approved actions
# -> ask the LLM to explain the verified results.
"""Structured LangGraph workflow with MCP tool orchestration, deterministic risk checks, and HITL."""

from __future__ import annotations

import json
import logging
import operator
import re
import sys
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence, TypedDict

# LangChain supplies the model/message/tool abstractions; LangGraph supplies the stateful
# workflow graph, checkpointing, conditional routing, and human-in-the-loop interruption.
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

# ==========================================
# 1. SETUP & PATH RESOLUTION
# ==========================================
# Resolve the repository root so this module can be run both as an imported module and
# directly from the command line without depending on the caller's working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These are the older in-process LangChain tools used by the legacy ReAct graph below.
# The structured operations workflow primarily discovers tools from the MCP servers instead.
from src.agent_tools import (
    fetch_corridor_conditions,
    query_telemetry_db,
    search_compliance_sop,
)
from src.config import Settings, get_settings
from src.mcp_client import MCPClientManager, get_mcp_client, shutdown_mcp_client
from src.risk_rules import (
    TelemetrySnapshot,
    evaluate_telemetry_compliance,
    explain_shipment_risk,
)
from src.services import operations_service

logger = logging.getLogger(__name__)

# Shared business instructions are stored outside this Python file so prompt wording can
# be maintained separately from orchestration logic.
PROMPT_PATH = PROJECT_ROOT / "src" / "prompts" / "system_prompt.txt"
DEFAULT_TOOLS = [query_telemetry_db, fetch_corridor_conditions, search_compliance_sop]

# The router must choose one of these four workflow paths for each incoming request.
IntentType = Literal["operational_incident", "analytics_query", "sop_policy_qa", "general_chat"]


# Minimal state for the older two-node ReAct graph: conversation messages only.
# This is separate from WorkflowState, which carries the structured operations workflow.
class AgentState(TypedDict):
    """Legacy simple ReAct conversation graph state."""

    messages: Annotated[list[BaseMessage], add_messages]


# Shared data passed from node to node in the main workflow.
# Each node returns only the fields it updates; LangGraph merges those updates into state.
# add_messages appends/merges conversation messages, while operator.add accumulates trace entries.
class WorkflowState(TypedDict):
    """Structured cold-chain operations workflow state."""

    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    turn_id: str
    intent: IntentType
    routing_rationale: str
    telemetry_records: list[dict[str, Any]]
    temperature_trend: dict[str, Any] | None
    corridor_findings: list[dict[str, Any]]
    sop_matches: list[dict[str, Any]]
    risk_assessment: dict[str, Any] | None
    proposed_interventions: list[dict[str, Any]]
    pending_alerts: list[dict[str, Any]]
    approval_decision: dict[str, Any] | None
    execution_results: list[dict[str, Any]]
    execution_trace: Annotated[list[dict[str, Any]], operator.add]


# Structured representation of an intent decision. The current router also accepts JSON
# parsed from a normal model response, so this schema is descriptive rather than directly used.
class RouterOutput(BaseModel):
    """Structured routing classification for incoming dispatcher requests."""

    intent: IntentType
    rationale: str = Field(description="Brief 1-sentence justification for the selected route.")


# Cache the prompt after its first disk read; the same process reuses it on later turns.
@lru_cache(maxsize=1)
def load_system_prompt(prompt_path: Path = PROMPT_PATH) -> str:
    """Load system instructions from disk with a safe fallback."""
    # Load the business-structured system prompt from the external file
    try:
        content = prompt_path.read_text(encoding="utf-8").strip()
        if content:
            return content
    except OSError as exc:
        logger.warning("Could not read system prompt at %s: %s", prompt_path, exc)
    return "You are a helpful cold-chain logistics AI assistant." # Basic fallback


# ==========================================
# 2. FACTORY INITIALIZATION: AGENT REASONER LLM
# ==========================================
# Build one configured chat-model client. NVIDIA is selected when configured; otherwise
# the code uses an OpenAI-compatible endpoint, intended here for local Ollama execution.
def build_llm(settings: Settings | None = None) -> BaseChatModel:
    """Construct the configured LLM client (NVIDIA NIM or OpenAI-compatible local Ollama)."""
        # Resolve shared runtime configuration once and reuse these dependencies across node calls.
    cfg = settings or get_settings()
    provider = cfg.normalized_agent_llm

        # Import the provider integration only when it is needed, avoiding an eager dependency
        # on the NVIDIA package for users running the local Ollama fallback.
    if provider == "NVIDIA":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        logger.info("Initializing NVIDIA NIM LLM [%s].", cfg.nvidia_model)
        kwargs: dict[str, Any] = {
            "model": cfg.nvidia_model,
            "temperature": 0,
            "timeout": 120.0,
        }
        if cfg.nvidia_api_key and cfg.nvidia_api_key.get_secret_value():
            kwargs["api_key"] = cfg.nvidia_api_key.get_secret_value()
        return ChatNVIDIA(**kwargs)

        # ChatOpenAI is used as a compatible client; the base_url points it at the local server.
    # FALLBACK / DEFAULT RUNNER MODE
    from langchain_openai import ChatOpenAI

    logger.info("Initializing Ollama OpenAI-compatible LLM [%s] at %s.", cfg.ollama_model, cfg.ollama_base_url)
    return ChatOpenAI(
        model=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        api_key="ollama",
        temperature=0,
        max_tokens=1024,
        timeout=cfg.llm_timeout_sec,
    )


# ==========================================
# 3. GRAPH ARCHITECTURE ASSEMBLY
# ==========================================
# LEGACY GRAPH: a compact ReAct loop that binds the original in-process DEFAULT_TOOLS.
# The newer build_operations_workflow() below is the main structured MCP workflow.
def build_agent_graph(
    llm: BaseChatModel | None = None,
    tools: Sequence[Any] | None = None,
    checkpointer: Any = None,
    system_prompt: str | None = None,
):
    """Compile a simple ReAct LangGraph agent with guaranteed system prompt injection."""
    active_tools = list(tools) if tools is not None else list(DEFAULT_TOOLS)
    active_llm = llm if llm is not None else build_llm()
    llm_with_tools = active_llm.bind_tools(active_tools)
    prompt_text = system_prompt if system_prompt is not None else load_system_prompt()

            # Ensure the system prompt is the first message, then let the LLM either answer
            # or request a tool call. ToolNode executes requested tools and loops back here.
    def reasoning_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=prompt_text), *messages]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

        # ReAct graph topology: START -> reasoner -> (tools -> reasoner)* -> END when no tool is requested.
    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("reasoner", reasoning_node)
    graph_builder.add_node("tools", ToolNode(active_tools))
    graph_builder.add_edge(START, "reasoner")
    graph_builder.add_conditional_edges("reasoner", tools_condition)
    graph_builder.add_edge("tools", "reasoner")

        # MemorySaver keeps graph checkpoints in process memory. It supports pause/resume while the
        # process lives, but it is not durable storage across application restarts.
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph_builder.compile(checkpointer=active_checkpointer)


# Conversation helper: retrieve the latest human-authored request, not the latest AI/tool reply.
def _extract_latest_user_text(messages: Sequence[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content or "").strip()
    return str(messages[-1].content or "").strip() if messages else ""


# The router LLM may wrap JSON in Markdown fences or explanatory text; extract the first
# outermost object and return None if it cannot be parsed safely.
def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


# Fast, deterministic first-pass routing based on request keywords. The LLM may refine this
# classification later, but these cues provide a fallback if the model call fails.
def _heuristic_classify_intent(user_text: str) -> tuple[IntentType, str]:
    lower = user_text.lower()
    sop_cues = (
        "sop",
        "policy",
        "tier 1",
        "tier 2",
        "escalation",
        "threshold",
        "procedure",
        "protocol",
        "compliance rule",
        "difference between",
    )
    incident_cues = (
        "breach",
        "violation",
        "violate",
        "approaching",
        "excursion",
        "incident",
        "temperature",
        "weather",
        "corridor",
        "divert",
        "intervene",
        "intervention",
        "near ",
        "lat",
        "lon",
        "los angeles",
        "long beach",
        "at-risk",
        "at risk",
        "high risk",
        "delay",
        "shipment",
        "vehicle",
    )
    analytics_cues = (
        "how many",
        "count",
        "summary",
        "average",
        "metrics",
        "overview",
        "statistics",
        "distribution",
    )

    if any(cue in lower for cue in analytics_cues) and not any(
        w in lower for w in ("violat", "breach", "interven", "divert", "weather", "corridor", "approaching")
    ):
        return "analytics_query", "Fleet aggregate analytics or summary metric query detected."
    if any(cue in lower for cue in incident_cues):
        return "operational_incident", "Active shipment, telemetry, weather, or incident evaluation query detected."
    if any(cue in lower for cue in sop_cues):
        return "sop_policy_qa", "SOP compliance or operational procedure question detected."
    return "general_chat", "General conversational or clarification request."


# Normalize different MCP/LangChain return shapes into a dictionary so downstream nodes
# can extract records, weather observations, metrics, and SOP matches consistently.
def _parse_mcp_tool_payload(raw_content: Any) -> dict[str, Any]:
    if isinstance(raw_content, dict):
        return raw_content
    if isinstance(raw_content, str):
        try:
            parsed = json.loads(raw_content)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"text": str(raw_content)}


# DETERMINISTIC COORDINATION LAYER:
# Convert retrieved telemetry dictionaries into validated Pydantic snapshots, run the
# explicit risk rules, and translate rule violations into proposed actions.
# The LLM does not decide whether a numeric threshold has been crossed.
def _build_interventions_for_records(
    telemetry_records: list[dict[str, Any]],
    temperature_trend: dict[str, Any] | None,
    sop_matches: list[dict[str, Any]],
    external_temp_c: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic SOP threshold checks + trend checks to build structured risk & actions."""
    evaluations: list[dict[str, Any]] = []
    proposed: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set()

        # Limit detailed rule evaluation to the five highest-priority records to keep the
        # dispatcher review focused; this ordering is a prioritization heuristic, not a risk rule.
    # Prioritize highest-temperature / highest-delay shipments first
    sorted_records = sorted(
        telemetry_records,
        key=lambda r: (
            float(r.get("Current_Temperature_C") or -999.0),
            float(r.get("Delay_Probability") or 0.0),
            float(r.get("Port_Congestion_Level") or 0.0),
        ),
        reverse=True,
    )

    for rec in sorted_records[:5]:
        temp_val = rec.get("Current_Temperature_C")
        if temp_val is None:
            continue
        snap = TelemetrySnapshot(
            synthetic_shipment_id=rec.get("Synthetic_Shipment_ID"),
            synthetic_vehicle_id=rec.get("Synthetic_Vehicle_ID"),
            latitude=rec.get("Latitude"),
            longitude=rec.get("Longitude"),
            current_temperature_c=float(temp_val),
            port_congestion_level=float(rec.get("Port_Congestion_Level") or 0.0),
            delay_probability=min(1.0, max(0.0, float(rec.get("Delay_Probability") or 0.0))),
            risk_classification=str(rec.get("Risk_Classification") or "Low Risk"),
        )
                # Rule engine produces structured violations/severity; explain_shipment_risk adds
                # an explanatory score and factors for presentation. These are distinct outputs.
        assessment = evaluate_telemetry_compliance(snap)
        explained = explain_shipment_risk(snap, trend=temperature_trend, external_temp_c=external_temp_c)
        evaluations.append(
            {
                "synthetic_shipment_id": snap.synthetic_shipment_id,
                "synthetic_vehicle_id": snap.synthetic_vehicle_id,
                "latitude": snap.latitude,
                "longitude": snap.longitude,
                "current_temperature_c": snap.current_temperature_c,
                "port_congestion_level": snap.port_congestion_level,
                "delay_probability": snap.delay_probability,
                "risk_classification": snap.risk_classification,
                "risk_score": explained["risk_score"],
                "health_status": explained["health_status"],
                "explanation": explained["explanation"],
                "factors": explained["factors"],
                "assessment": assessment.model_dump(),
            }
        )

        for v in assessment.violations:
            target_key = (str(snap.synthetic_shipment_id or ""), v.rule_code)
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            proposed.append(
                {
                    "action_type": v.rule_code,
                    "synthetic_shipment_id": snap.synthetic_shipment_id,
                    "synthetic_vehicle_id": snap.synthetic_vehicle_id,
                    "severity": v.severity,
                    "proposed_action": v.recommended_action,
                    "rationale": v.summary,
                    "sop_citation": v.sop_citation,
                    "requires_human_approval": v.requires_human_approval,
                    "simulated": True,
                }
            )

        # A rising trend can justify a preventive action even before the hard temperature limit
        # is crossed. This proposal is added separately from per-record rule violations.
    if temperature_trend and temperature_trend.get("approaching_breach"):
        veh_id = (
            sorted_records[0].get("Synthetic_Vehicle_ID")
            if sorted_records
            else None
        )
        shp_id = (
            sorted_records[0].get("Synthetic_Shipment_ID")
            if sorted_records
            else None
        )
        if (str(shp_id or ""), "PREVENTIVE_COOLING_CHECK") not in seen_targets:
            proposed.append(
                {
                    "action_type": "PREVENTIVE_COOLING_CHECK",
                    "synthetic_shipment_id": shp_id,
                    "synthetic_vehicle_id": veh_id,
                    "severity": "HIGH",
                    "proposed_action": (
                        "Dispatch preventive cooling unit diagnostic and driver reefer check "
                        "before IoT temperature crosses the 4.0°C fresh perishables limit."
                    ),
                    "rationale": (
                        f"Temperature trend is rising (latest={temperature_trend.get('latest_temp_c')}°C, "
                        f"delta={temperature_trend.get('temp_delta_c')}°C across {temperature_trend.get('point_count')} readings)."
                    ),
                    "sop_citation": "Cold_Chain_Incident_SOP_v2.md §1 (Fresh Perishables 0.0°C–4.0°C preventive threshold)",
                    "requires_human_approval": True,
                    "simulated": True,
                }
            )

    severities = {item["severity"] for item in proposed}
    if "CRITICAL" in severities:
        overall = "CRITICAL"
    elif "HIGH" in severities:
        overall = "HIGH"
    elif any(e["assessment"]["overall_severity"] == "MODERATE" for e in evaluations):
        overall = "MODERATE"
    else:
        overall = "LOW"

    requires_approval = any(item.get("requires_human_approval") for item in proposed)
        # Return at most three proposals. The summary count above is calculated before this cap.
    # Keep top 3 highest-severity interventions so dispatcher approvals remain focused
    severity_rank = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}
    proposed.sort(key=lambda item: severity_rank.get(item["severity"], 9))

    risk_summary = {
        "overall_severity": overall,
        "evaluated_count": len(evaluations),
        "violation_count": len(proposed),
        "requires_human_approval": requires_approval,
        "temperature_trend": temperature_trend,
        "max_risk_score": max((e["risk_score"] for e in evaluations), default=0),
        "evaluations": evaluations,
        "sop_sources_used": sorted({m.get("source_file", "SOP") for m in sop_matches}),
    }
    return risk_summary, proposed[:3]


# Convert UI/CLI resume values into one consistent decision shape for the operations service.
# A modified action is represented as MODIFIED_AND_APPROVED; other unrecognized inputs reject.
def _normalize_human_decision(raw_resume: Any) -> dict[str, Any]:
    """Normalize human resume payload from CLI or Streamlit UI."""
    if isinstance(raw_resume, dict):
        raw_decision = str(raw_resume.get("decision") or "rejected").strip().lower()
        reviewer = str(raw_resume.get("reviewer") or "Dispatcher").strip()
        notes = str(raw_resume.get("notes") or raw_resume.get("reviewer_notes") or "").strip()
        modified_action = raw_resume.get("modified_action")
    else:
        text_val = str(raw_resume or "").strip().lower()
        raw_decision = "approved" if text_val in {"y", "yes", "approve", "approved"} else "rejected"
        reviewer = "Dispatcher"
        notes = "" if text_val in {"y", "yes", "approve", "approved", "n", "no", "reject", "rejected"} else str(raw_resume)
        modified_action = None

    if raw_decision in {"approve", "approved", "yes", "y"}:
        status = "MODIFIED_AND_APPROVED" if (modified_action and str(modified_action).strip()) else "APPROVED"
    elif raw_decision in {"modify", "modified", "modified_and_approved"}:
        status = "MODIFIED_AND_APPROVED"
    else:
        status = "REJECTED"

    return {
        "decision": status,
        "approved": status in {"APPROVED", "MODIFIED_AND_APPROVED"},
        "reviewer": reviewer or "Dispatcher",
        "reviewer_notes": notes,
        "modified_action": str(modified_action).strip() if modified_action else None,
    }


# MAIN WORKFLOW FACTORY:
# Construct the LangGraph nodes and edges, wiring together the LLM, MCP client, deterministic
# risk rules, Operations service, and approval interrupt. Dependencies can be injected for tests.
def build_operations_workflow(
    llm: BaseChatModel | None = None,
    mcp_client: MCPClientManager | None = None,
    checkpointer: Any = None,
    settings: Settings | None = None,
    enable_audit_writes: bool = True,
):
    """Compile the structured LangGraph cold-chain workflow backed by 3 MCP servers and HITL."""
    cfg = settings or get_settings()
    active_llm = llm if llm is not None else build_llm(cfg)
    active_mcp = mcp_client if mcp_client is not None else get_mcp_client()
    system_instructions = load_system_prompt()

            # Centralized best-effort audit helper. The operations service handles persistence errors;
            # disabling audit writes here does not disable the workflow itself.
    def _audit(session_id: str, node: str, tool_name: str, payload: Any) -> None:
        if enable_audit_writes:
            operations_service.write_audit_event(
                session_id=session_id,
                node_executed=node,
                tool_name=tool_name,
                payload=payload,
                settings=cfg,
            )

            # NODE 1 — ROUTER:
            # Read the latest request, establish session/turn identifiers, classify intent, and
            # append a trace/audit event. The thread_id lets LangGraph resume the same conversation.
    def router_node(state: WorkflowState, config: dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        user_text = _extract_latest_user_text(state.get("messages", []))
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
        session_id = str(state.get("session_id") or thread_id or uuid.uuid4().hex[:12])
        turn_id = uuid.uuid4().hex[:8]

                # Start with cheap keyword rules so routing still works if the LLM router is unavailable.
        intent, rationale = _heuristic_classify_intent(user_text)
                # Ask the LLM for a structured classification refinement. This is routing assistance,
                # not the deterministic risk assessment and not permission to execute an intervention.
        # Refine non-obvious requests with LLM router while preserving deterministic safety cues
        try:
            router_prompt = (
                "Classify the logistics dispatcher request into exactly one JSON object with keys "
                '`intent` ("operational_incident", "analytics_query", "sop_policy_qa", or "general_chat") '
                "and `rationale`.\n"
                "- operational_incident: investigating active/near-location shipments, temperature excursions/violations, weather/corridor hazards, risk evaluation, or recommending interventions.\n"
                "- analytics_query: aggregate fleet statistics, counts, summaries without incident intervention.\n"
                "- sop_policy_qa: asking about SOP rules, thresholds, tiers, or compliance policies.\n"
                "- general_chat: greetings or general non-tool questions.\n"
                f"Request: {user_text}"
            )
            resp = active_llm.invoke([HumanMessage(content=router_prompt)])
            parsed = _extract_json_object(str(getattr(resp, "content", "") or ""))
            if parsed and parsed.get("intent") in {
                "operational_incident",
                "analytics_query",
                "sop_policy_qa",
                "general_chat",
            }:
                intent = parsed["intent"]
                if parsed.get("rationale"):
                    rationale = str(parsed["rationale"])
        except Exception as exc:
            logger.debug("Router LLM fallback to heuristic classification: %s", exc)

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace = {
            "turn_id": turn_id,
            "node": "router",
            "server": "orchestrator",
            "tool": "classify_intent",
            "status": "ok",
            "duration_ms": duration_ms,
            "summary": f"intent={intent} ({rationale})",
        }
        _audit(session_id, "router", "classify_intent", trace)

        return {
            "session_id": session_id,
            "turn_id": turn_id,
            "intent": intent,
            "routing_rationale": rationale,
            "telemetry_records": [],
            "temperature_trend": None,
            "corridor_findings": [],
            "sop_matches": [],
            "risk_assessment": None,
            "proposed_interventions": [],
            "pending_alerts": [],
            "approval_decision": None,
            "execution_results": [],
            "execution_trace": [trace],
        }

            # ROUTING DECISION:
            # General chat skips tools; policy questions retrieve SOPs; analytics and incidents
            # enter the investigation path (which may later proceed to risk assessment).
    def route_after_router(state: WorkflowState) -> str:
        intent = state.get("intent", "general_chat")
                    # General conversation uses the normal chat history; operational/policy responses
                    # use a compact, explicit evidence payload assembled by this workflow.
        if intent == "general_chat":
            return "respond"
        if intent == "sop_policy_qa":
            return "sop_research"
        return "investigate"

            # NODE 2A — SOP-ONLY RESEARCH:
            # For a policy question, retrieve relevant SOP passages and list available source files.
            # This path returns the retrieved evidence for the response; it does not assess shipments.
    def sop_research_node(state: WorkflowState) -> dict[str, Any]:
        user_text = _extract_latest_user_text(state.get("messages", []))
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")

        sop_res = active_mcp.call_tool(
            "corridor-knowledge",
            "search_compliance_sop",
            {"query": user_text, "top_k": cfg.sop_top_k},
        )
        sources_res = active_mcp.call_tool(
            "corridor-knowledge",
            "list_sop_sources",
            {},
        )
        matches = (sop_res.get("data") or {}).get("matches", [])
        traces = [
            {
                "turn_id": turn_id,
                "node": "sop_research",
                "server": "corridor-knowledge",
                "tool": "search_compliance_sop",
                "status": sop_res.get("status", "ok"),
                "duration_ms": sop_res.get("duration_ms", 0.0),
                "summary": f"retrieved {len(matches)} SOP match(es)",
            },
            {
                "turn_id": turn_id,
                "node": "sop_research",
                "server": "corridor-knowledge",
                "tool": "list_sop_sources",
                "status": sources_res.get("status", "ok"),
                "duration_ms": sources_res.get("duration_ms", 0.0),
                "summary": f"listed {(sources_res.get('data') or {}).get('count', 0)} SOP source(s)",
            },
        ]
        _audit(session_id, "sop_research", "search_compliance_sop", {"matches": len(matches), "query": user_text})
        return {
            "sop_matches": matches,
            "execution_trace": traces,
        }

            # NODE 2B — INVESTIGATION:
            # Dynamically discover read-only tools from Fleet Data and Corridor & Knowledge MCP servers,
            # expose them to the LLM, and execute the tool calls it requests within a bounded loop.
            # Operations/mutation tools are deliberately not exposed during this investigation phase.
    def investigate_node(state: WorkflowState) -> dict[str, Any]:
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")
        user_text = _extract_latest_user_text(state.get("messages", []))
        intent = state.get("intent", "operational_incident")

                # Bridge MCP tools into LangChain tool objects so the model can use normal bind_tools().
        mcp_tools = active_mcp.build_langchain_tools(["fleet-data", "corridor-knowledge"])
        tool_map = {t.name: t for t in mcp_tools}
        llm_with_tools = active_llm.bind_tools(mcp_tools)

        investigation_prompt = (
            f"{system_instructions}\n\n"
            "INVESTIGATION PHASE INSTRUCTIONS:\n"
            f"- Detected workflow intent: {intent}\n"
            "- You have read-only MCP tools across `fleet-data` and `corridor-knowledge`.\n"
            "- For location or incident checks: call `query_fleet_near_location` or `get_at_risk_shipments`, "
            "optionally call `get_vehicle_telemetry_history` to check temperature trend, call `fetch_corridor_conditions` "
            "for live weather at the target coordinates, and call `search_compliance_sop` for SOP rules.\n"
            "- For aggregate fleet analytics: call `get_fleet_summary_metrics` or `execute_validated_readonly_query`.\n"
            "- Once you have gathered sufficient tool evidence, reply concisely summarizing facts gathered."
        )
        working_messages: list[BaseMessage] = [
            SystemMessage(content=investigation_prompt),
            HumanMessage(content=user_text),
        ]

        telemetry_records: list[dict[str, Any]] = []
        seen_shp_ids: set[str] = set()
        latest_trend: dict[str, Any] | None = None
        corridor_findings: list[dict[str, Any]] = []
        sop_matches: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

                    # Bound the agent/tool loop to avoid unlimited model-tool cycles in one investigation.
        for step_idx in range(cfg.max_investigation_steps):
            ai_msg = llm_with_tools.invoke(working_messages)
            working_messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                break

            for tc in tool_calls:
                tname = tc.get("name", "")
                targs = tc.get("args") or {}
                tid = tc.get("id") or f"call_{step_idx}_{tname}"
                tool_obj = tool_map.get(tname)

                if tool_obj is None:
                    err_json = json.dumps({"status": "error", "error": f"Unknown tool '{tname}'"})
                    working_messages.append(ToolMessage(content=err_json, tool_call_id=tid, name=tname))
                    traces.append(
                        {
                            "turn_id": turn_id,
                            "node": "investigate",
                            "server": "unknown",
                            "tool": tname,
                            "status": "error",
                            "duration_ms": 0.0,
                            "summary": "unknown tool requested by LLM",
                        }
                    )
                    continue

                                # Invoke the selected MCP-backed LangChain tool; the MCP client forwards this
                                # call to the appropriate isolated server process and returns its result.
                raw_output = tool_obj.invoke(targs)
                parsed_envelope = _parse_mcp_tool_payload(raw_output)
                server_name = str(parsed_envelope.get("server") or "mcp")
                duration_ms = float(parsed_envelope.get("duration_ms") or 0.0)
                tool_status = str(parsed_envelope.get("status") or "ok")
                data = parsed_envelope.get("data") if isinstance(parsed_envelope.get("data"), dict) else parsed_envelope

                                # Preserve useful structured outputs in WorkflowState for deterministic evaluation
                                # and final synthesis. The LLM conversation also receives the raw tool response.
                # Extract structured artifacts from MCP tool payload
                if isinstance(data, dict):
                    for rec in data.get("records") or []:
                        if isinstance(rec, dict):
                            sid = str(rec.get("Synthetic_Shipment_ID") or json.dumps(rec, sort_keys=True, default=str))
                            if sid not in seen_shp_ids:
                                seen_shp_ids.add(sid)
                                telemetry_records.append(rec)
                    if isinstance(data.get("temperature_trend"), dict):
                        latest_trend = data["temperature_trend"]
                    if "observed_weather" in data:
                        corridor_findings.append(data)
                    if isinstance(data.get("matches"), list):
                        sop_matches.extend(data["matches"])
                    if isinstance(data.get("metrics"), dict):
                        corridor_findings.append({"fleet_summary_metrics": data["metrics"]})

                trace_entry = {
                    "turn_id": turn_id,
                    "node": "investigate",
                    "server": server_name,
                    "tool": tname,
                    "status": tool_status,
                    "duration_ms": duration_ms,
                    "args": targs,
                    "summary": f"{server_name}.{tname} -> {tool_status} ({duration_ms} ms)",
                }
                traces.append(trace_entry)
                _audit(session_id, "investigate", f"{server_name}.{tname}", {"args": targs, "output": parsed_envelope})

                working_messages.append(
                    ToolMessage(
                        content=raw_output if isinstance(raw_output, str) else json.dumps(raw_output, default=str),
                        tool_call_id=tid,
                        name=tname,
                    )
                )

                # Safety/grounding fallback: incidents should carry SOP context even if the model did not
                # choose to call the SOP search tool during its investigation loop.
        # Ensure SOP context is always grounded for operational incidents even if LLM skipped SOP search
        if intent == "operational_incident" and not sop_matches:
            sop_res = active_mcp.call_tool(
                "corridor-knowledge",
                "search_compliance_sop",
                {"query": "cold-chain temperature breach port congestion escalation", "top_k": cfg.sop_top_k},
            )
            fallback_matches = (sop_res.get("data") or {}).get("matches", [])
            sop_matches.extend(fallback_matches)
            traces.append(
                {
                    "turn_id": turn_id,
                    "node": "investigate",
                    "server": "corridor-knowledge",
                    "tool": "search_compliance_sop",
                    "status": sop_res.get("status", "ok"),
                    "duration_ms": sop_res.get("duration_ms", 0.0),
                    "summary": f"auto-grounded {len(fallback_matches)} SOP clause(s)",
                }
            )

        return {
            "telemetry_records": telemetry_records,
            "temperature_trend": latest_trend,
            "corridor_findings": corridor_findings,
            "sop_matches": sop_matches,
            "execution_trace": traces,
        }

            # Incidents proceed to deterministic assessment even when no telemetry was found, so the
            # workflow can report that evidence is missing rather than silently treating it as safe.
    def route_after_investigate(state: WorkflowState) -> str:
        if state.get("telemetry_records") or state.get("intent") == "operational_incident":
            return "risk_assessment"
        return "respond"

            # NODE 3 — RISK ASSESSMENT:
            # Run Python rules over collected telemetry/trend data, then optionally ask the LLM to
            # explain those results in plain language. The LLM synthesis does not replace the rules.
    def risk_assessment_node(state: WorkflowState) -> dict[str, Any]:
        started = time.perf_counter()
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")
        records = state.get("telemetry_records") or []
        trend = state.get("temperature_trend")
        sop_matches = state.get("sop_matches") or []
        corridor_findings = state.get("corridor_findings") or []

                # Extract ambient weather temperature for explanatory context only; it is not the cargo
                # temperature reading used by the cold-chain threshold checks.
        external_temp_c: float | None = None
        for cf in corridor_findings:
            obs = cf.get("observed_weather") if isinstance(cf, dict) else None
            if isinstance(obs, dict) and obs.get("temperature_c") is not None:
                try:
                    external_temp_c = float(obs["temperature_c"])
                    break
                except (TypeError, ValueError):
                    pass

        risk_summary, proposed = _build_interventions_for_records(
            records,
            trend,
            sop_matches,
            external_temp_c=external_temp_c,
        )

                # This is narrative synthesis: the deterministic result above remains the source of truth
                # for rule violations and severity. If the model call fails, use the factual fallback text.
        # AI synthesis explaining deterministic evaluation alongside weather/corridor findings
        ai_risk_summary = (
            f"Deterministic evaluation checked {risk_summary['evaluated_count']} shipment record(s): "
            f"overall severity={risk_summary['overall_severity']}, proposed interventions={len(proposed)}."
        )
        try:
            synth_prompt = (
                "Write a concise 2-3 sentence operational risk assessment explaining the deterministic "
                "SOP threshold findings, temperature trend (if present), and external weather context. "
                "Do not invent IDs or rules.\n"
                f"Risk Assessment Data: {json.dumps(risk_summary, default=str)}\n"
                f"Corridor Findings: {json.dumps(state.get('corridor_findings', []), default=str)}"
            )
            resp = active_llm.invoke([HumanMessage(content=synth_prompt)])
            if getattr(resp, "content", None):
                ai_risk_summary = str(resp.content).strip()
        except Exception as exc:
            logger.debug("Risk summary LLM synthesis fallback: %s", exc)

        risk_summary["ai_risk_summary"] = ai_risk_summary
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace = {
            "turn_id": turn_id,
            "node": "risk_assessment",
            "server": "deterministic_rules+llm",
            "tool": "evaluate_telemetry_compliance",
            "status": "ok",
            "duration_ms": duration_ms,
            "summary": f"severity={risk_summary['overall_severity']}, interventions={len(proposed)}",
        }
        _audit(session_id, "risk_assessment", "evaluate_telemetry_compliance", risk_summary)

        return {
            "risk_assessment": risk_summary,
            "proposed_interventions": proposed,
            "execution_trace": [trace],
        }

            # Only operational incidents with proposals flagged for human approval enter the alert
            # and HITL path. Other requests proceed directly to a user-facing response.
    def route_after_risk(state: WorkflowState) -> str:
        risk = state.get("risk_assessment") or {}
        proposed = state.get("proposed_interventions") or []
        if (
            state.get("intent") == "operational_incident"
            and risk.get("requires_human_approval")
            and proposed
        ):
            return "prepare_alerts"
        return "respond"

            # NODE 4 — PREPARE ALERTS:
            # Persist each proposed intervention as PENDING_APPROVAL through the Operations MCP server.
            # This happens before interrupt(), so the dispatcher sees stable alert identifiers.
    def prepare_alerts_node(state: WorkflowState) -> dict[str, Any]:
        """Persist PENDING_APPROVAL operational alerts once before HITL interrupt suspends."""
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")
        proposed = state.get("proposed_interventions") or []

        pending_alerts: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

        for item in proposed:
            alert_res = active_mcp.call_tool(
                "operations",
                "create_operational_alert",
                {
                    "session_id": session_id,
                    "severity": item["severity"],
                    "action_type": item["action_type"],
                    "proposed_action": item["proposed_action"],
                    "rationale": item["rationale"],
                    "sop_citation": item["sop_citation"],
                    "synthetic_shipment_id": item.get("synthetic_shipment_id"),
                    "synthetic_vehicle_id": item.get("synthetic_vehicle_id"),
                },
            )
            alert_data = (alert_res.get("data") or {}).get("alert") or {}
            if alert_data:
                alert_data["persisted_to_db"] = (alert_res.get("data") or {}).get("persisted_to_db", False)
                pending_alerts.append(alert_data)
            traces.append(
                {
                    "turn_id": turn_id,
                    "node": "prepare_alerts",
                    "server": "operations",
                    "tool": "create_operational_alert",
                    "status": alert_res.get("status", "ok"),
                    "duration_ms": alert_res.get("duration_ms", 0.0),
                    "summary": f"created alert {alert_data.get('alert_code', 'unknown')}",
                }
            )

        return {
            "pending_alerts": pending_alerts,
            "execution_trace": traces,
        }

            # NODE 5 — HUMAN-IN-THE-LOOP GATE:
            # interrupt() suspends this graph thread and returns the approval payload to the UI/CLI.
            # The graph resumes at this point when resume_workflow_turn() supplies Command(resume=...).
    def approval_gate_node(state: WorkflowState) -> dict[str, Any]:
        """Idempotent HITL gate: suspends cleanly and parses dispatcher resume decision."""
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")
        pending_alerts = state.get("pending_alerts") or []
        risk = state.get("risk_assessment") or {}

                # No action is executed while paused. The interrupt is a checkpointed pause, not a normal
                # function return; a checkpointer and the same thread_id are needed to resume it.
        human_payload = interrupt(
            {
                "type": "intervention_approval",
                "session_id": session_id,
                "turn_id": turn_id,
                "overall_severity": risk.get("overall_severity", "HIGH"),
                "max_risk_score": risk.get("max_risk_score", 0),
                "risk_summary": risk.get("ai_risk_summary", ""),
                "pending_alerts": pending_alerts,
                "instructions": (
                    "Consequential cold-chain interventions require dispatcher sign-off. "
                    "Respond with Approve, Reject, or Modify."
                ),
            }
        )
        normalized = _normalize_human_decision(human_payload)
        trace = {
            "turn_id": turn_id,
            "node": "approval_gate",
            "server": "human_in_the_loop",
            "tool": "interrupt_resume",
            "status": "ok",
            "duration_ms": 0.0,
            "summary": f"human decision={normalized['decision']} by {normalized['reviewer']}",
        }

        return {
            "approval_decision": normalized,
            "execution_trace": [trace],
        }

            # NODE 6 — RECORD DECISION AND EXECUTE:
            # Record the dispatcher decision for every pending alert. Only approved decisions call
            # execute_approved_intervention; rejected decisions produce a skipped-execution result.
            # The Operations service currently performs simulated execution, not real dispatch.
    def execute_action_node(state: WorkflowState) -> dict[str, Any]:
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")
        pending_alerts = state.get("pending_alerts") or []
        decision_info = state.get("approval_decision") or {"decision": "REJECTED", "approved": False, "reviewer": "Dispatcher"}

        execution_results: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

        for alert in pending_alerts:
            code = alert.get("alert_code")
            if not code:
                continue

            dec_res = active_mcp.call_tool(
                "operations",
                "record_intervention_decision",
                {
                    "alert_code": code,
                    "decision": decision_info["decision"],
                    "reviewer": decision_info.get("reviewer", "Dispatcher"),
                    "reviewer_notes": decision_info.get("reviewer_notes", ""),
                    "modified_action": decision_info.get("modified_action"),
                    "session_id": session_id,
                },
            )
            traces.append(
                {
                    "turn_id": turn_id,
                    "node": "execute_action",
                    "server": "operations",
                    "tool": "record_intervention_decision",
                    "status": dec_res.get("status", "ok"),
                    "duration_ms": dec_res.get("duration_ms", 0.0),
                    "summary": f"{code} -> {decision_info['decision']}",
                }
            )

                            # Approval is the gate: rejected interventions never reach the execution tool.
            if decision_info.get("approved"):
                exec_res = active_mcp.call_tool(
                    "operations",
                    "execute_approved_intervention",
                    {
                        "alert_code": code,
                        "executor": f"Cloud-Chain Copilot (Approved by {decision_info.get('reviewer', 'Dispatcher')})",
                        "session_id": session_id,
                    },
                )
                exec_data = exec_res.get("data") or {}
                execution_results.append(exec_data)
                traces.append(
                    {
                        "turn_id": turn_id,
                        "node": "execute_action",
                        "server": "operations",
                        "tool": "execute_approved_intervention",
                        "status": exec_res.get("status", "ok"),
                        "duration_ms": exec_res.get("duration_ms", 0.0),
                        "summary": f"executed {code} (simulated={exec_data.get('is_simulated', True)})",
                    }
                )
            else:
                execution_results.append(
                    {
                        "alert_code": code,
                        "execution_status": "REJECTED_BY_DISPATCHER",
                        "is_simulated": True,
                        "outcome": f"Execution skipped; dispatcher rejected intervention ({decision_info.get('reviewer_notes') or 'no notes'}).",
                    }
                )

        return {
            "execution_results": execution_results,
            "execution_trace": traces,
        }

            # FINAL NODE — RESPONSE SYNTHESIS:
            # Assemble verified state from earlier nodes and ask the LLM to explain what happened.
            # The model is instructed not to invent measurements, identifiers, SOP clauses, or outcomes.
    def respond_node(state: WorkflowState) -> dict[str, Any]:
        started = time.perf_counter()
        session_id = state.get("session_id", "default")
        turn_id = state.get("turn_id", "")
        user_text = _extract_latest_user_text(state.get("messages", []))
        intent = state.get("intent", "general_chat")

                # Keep the response grounded in collected evidence and workflow outcomes rather than
                # asking the LLM to independently re-investigate or make new operational decisions.
        context_payload = {
            "intent": intent,
            "telemetry_records": (state.get("telemetry_records") or [])[:10],
            "temperature_trend": state.get("temperature_trend"),
            "corridor_findings": state.get("corridor_findings") or [],
            "sop_matches": state.get("sop_matches") or [],
            "risk_assessment": state.get("risk_assessment"),
            "pending_alerts": state.get("pending_alerts") or [],
            "approval_decision": state.get("approval_decision"),
            "execution_results": state.get("execution_results") or [],
        }

        if intent == "general_chat":
            prompt_msgs = [
                SystemMessage(content=system_instructions),
                *state.get("messages", []),
            ]
        else:
            synth_instruction = (
                f"{system_instructions}\n\n"
                "FINAL RESPONSE SYNTHESIS RULES:\n"
                "- Base every number, location, temperature, weather reading, SOP clause, alert code, "
                "and execution outcome STRICTLY on the verified context below.\n"
                "- Do not invent native vehicle/shipment IDs; always label `SYN-SHP-*` and `SYN-VEH-*` as synthetic derived IDs.\n"
                "- Clearly state that any executed operational interventions are `[SIMULATED / AUDITABLE]` actions.\n"
                "- If `sop_matches` does not contain a requested policy detail, state explicitly that it is not specified in the retrieved SOPs.\n\n"
                f"VERIFIED WORKFLOW CONTEXT:\n{json.dumps(context_payload, default=str)}\n\n"
                f"USER REQUEST: {user_text}"
            )
            prompt_msgs = [HumanMessage(content=synth_instruction)]

        llm_error: str | None = None
        try:
            response = active_llm.invoke(prompt_msgs)
            final_text = str(getattr(response, "content", "") or "").strip()
        except Exception as exc:
            llm_error = str(exc)
            logger.warning("LLM synthesis failed in respond_node (%s); using deterministic fallback.", exc)
            final_text = ""

        if not final_text:
            if llm_error and intent != "general_chat":
                executed = state.get("execution_results", [])
                risks = state.get("risk_assessments", [])
                final_text = (
                    f"⚠️ **LLM synthesis timed out/failed** (`{llm_error}`), "
                    "but the workflow completed deterministically:\n\n"
                    f"- **Intent:** `{intent}`\n"
                    f"- **Risk Assessments:** {len(risks)} evaluated\n"
                    f"- **Executed Actions (Simulated/Auditable):** {len(executed)} recorded\n\n"
                    "Please check the **Operations & Audit** tab or expand the execution trace for full details."
                )
            elif llm_error:
                final_text = f"⚠️ Unable to reach the LLM right now (`{llm_error}`). Please retry."
            else:
                final_text = "Completed workflow evaluation, but no textual summary was returned."

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace = {
            "turn_id": turn_id,
            "node": "respond",
            "server": "orchestrator",
            "tool": "synthesize_final_response",
            "status": "ok",
            "duration_ms": duration_ms,
            "summary": f"generated {len(final_text)} chars",
        }
        _audit(session_id, "reasoner_final", "LLM Text Synthesis", final_text)

        return {
            "messages": [AIMessage(content=final_text)],
            "execution_trace": [trace],
        }

        # Assemble the directed graph. Each named node above is a step; edges determine what runs next.
    graph_builder = StateGraph(WorkflowState)
    graph_builder.add_node("router", router_node)
    graph_builder.add_node("sop_research", sop_research_node)
    graph_builder.add_node("investigate", investigate_node)
    graph_builder.add_node("risk_assessment", risk_assessment_node)
    graph_builder.add_node("prepare_alerts", prepare_alerts_node)
    graph_builder.add_node("approval_gate", approval_gate_node)
    graph_builder.add_node("execute_action", execute_action_node)
    graph_builder.add_node("respond", respond_node)

        # WORKFLOW TOPOLOGY:
        # START -> router -> (general response | SOP research | investigation)
        # investigation -> risk assessment when relevant -> (alerts -> approval -> execution | response)
        # Every successful path ends at respond -> END. The approval node can pause before execution.
    graph_builder.add_edge(START, "router")
    graph_builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "respond": "respond",
            "sop_research": "sop_research",
            "investigate": "investigate",
        },
    )
    graph_builder.add_edge("sop_research", "respond")
    graph_builder.add_conditional_edges(
        "investigate",
        route_after_investigate,
        {
            "risk_assessment": "risk_assessment",
            "respond": "respond",
        },
    )
    graph_builder.add_conditional_edges(
        "risk_assessment",
        route_after_risk,
        {
            "prepare_alerts": "prepare_alerts",
            "respond": "respond",
        },
    )
    graph_builder.add_edge("prepare_alerts", "approval_gate")
    graph_builder.add_edge("approval_gate", "execute_action")
    graph_builder.add_edge("execute_action", "respond")
    graph_builder.add_edge("respond", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph_builder.compile(checkpointer=active_checkpointer)


# Module-level singleton: compile the relatively expensive workflow once per process and
# protect lazy initialization/reset from concurrent callers.
_DEFAULT_AGENT_LOCK = threading.Lock()
_DEFAULT_AGENT: Any = None


# Public accessor used by the UI/CLI; lazily builds the structured graph on first use.
def get_operations_workflow():
    """Return lazily compiled structured LangGraph operations workflow singleton."""
    global _DEFAULT_AGENT
    with _DEFAULT_AGENT_LOCK:
        if _DEFAULT_AGENT is None:
            _DEFAULT_AGENT = build_operations_workflow()
        return _DEFAULT_AGENT


# Backward-compatible name retained for older code that expects get_default_agent().
def get_default_agent():
    """Backwards-compatible alias returning the active LangGraph workflow."""
    return get_operations_workflow()


# Test/settings utility: discard the compiled graph so the next accessor call rebuilds it.
def reset_default_agent() -> None:
    """Reset compiled singleton workflow (intended for tests or settings reload)."""
    global _DEFAULT_AGENT
    with _DEFAULT_AGENT_LOCK:
        _DEFAULT_AGENT = None


# Public entry point for a new user turn. thread_id is the checkpoint key used to keep
# this conversation/workflow separate from other dispatchers or browser sessions.
def run_workflow_turn(
    user_input: str,
    thread_id: str,
    workflow: Any = None,
) -> dict[str, Any]:
    """Invoke one workflow turn and return either final response or HITL interrupt payload."""
    active_graph = workflow or get_operations_workflow()
    config = {"configurable": {"thread_id": thread_id}}
    result = active_graph.invoke(
        {"messages": [HumanMessage(content=user_input)], "session_id": thread_id},
        config=config,
    )
    return _format_graph_outcome(active_graph, config, result)


# Public HITL resume entry point. The supplied decision is delivered to the suspended
# interrupt() call in the same graph thread; it does not start a fresh workflow from scratch.
def resume_workflow_turn(
    decision_payload: dict[str, Any] | str,
    thread_id: str,
    workflow: Any = None,
) -> dict[str, Any]:
    """Resume an interrupted LangGraph workflow thread with human approval/rejection."""
    active_graph = workflow or get_operations_workflow()
    config = {"configurable": {"thread_id": thread_id}}
    result = active_graph.invoke(Command(resume=decision_payload), config=config)
    return _format_graph_outcome(active_graph, config, result)


# Convert LangGraph internals into a UI-friendly response: either an approval request
# (interrupted) or a completed response string plus the final state.
def _format_graph_outcome(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    snapshot = graph.get_state(config)
    interrupts: list[Any] = []
    for task in getattr(snapshot, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            interrupts.append(getattr(intr, "value", intr))

    if interrupts:
        return {
            "status": "interrupted",
            "interrupt": interrupts[0],
            "state": result,
        }

    messages = result.get("messages") or []
    final_text = str(messages[-1].content) if messages else ""
    return {
        "status": "completed",
        "response": final_text,
        "state": result,
    }


# Compatibility proxy: importing this module does not immediately build the LLM/graph or
# launch MCP processes. The workflow is created only when an attribute is accessed.
class _LazyAgentProxy:
    """Backwards-compatible proxy exposing `fde_agent` without import-time network side effects."""

    def __getattr__(self, item: str) -> Any:
        return getattr(get_operations_workflow(), item)


fde_agent = _LazyAgentProxy()


# ==========================================
# 4. CHAT LOOP TESTING PANEL
# ==========================================
# Local CLI smoke-test interface. A production UI can call run_workflow_turn() and
# resume_workflow_turn() instead of using input()/print() here.
if __name__ == "__main__":
    cfg = get_settings()
    print("\n" + "=" * 62)
    print("🚀 Cloud-Chain Structured MCP + LangGraph Orchestrator Online")
    print(f"   LLM: [{cfg.normalized_agent_llm}] | Embeddings: [{cfg.normalized_embeddings_model}]")
    print("=" * 62 + "\n")

    thread_id = f"cli_{uuid.uuid4().hex[:8]}"
    try:
        while True:
            user_input = input("\nDispatcher > ").strip()
            if user_input.lower() in ["exit", "quit"]:
                break
            if not user_input:
                continue

                        # Start/resume a turn. If the graph pauses for approval, collect the decision below.
            outcome = run_workflow_turn(user_input, thread_id=thread_id)
                            # CLI HITL loop: display pending alerts, collect approve/reject/modify, then
                            # resume the exact same LangGraph thread until it completes.
            while outcome["status"] == "interrupted":
                intr = outcome["interrupt"]
                print("\n⚠️  HUMAN APPROVAL REQUIRED:")
                print(f"   Severity: {intr.get('overall_severity')}")
                print(f"   Summary : {intr.get('risk_summary')}")
                for alert in intr.get("pending_alerts", []):
                    print(
                        f"   - [{alert.get('alert_code')}] {alert.get('action_type')} "
                        f"({alert.get('synthetic_shipment_id') or 'Fleet'}): {alert.get('proposed_action')}"
                    )
                choice = input("\nDecision [approve/reject/modify] > ").strip().lower()
                notes = input("Reviewer notes (optional) > ").strip()
                modified = None
                if choice in {"modify", "m"}:
                    modified = input("Modified action text > ").strip()
                    choice = "modified_and_approved"
                outcome = resume_workflow_turn(
                    {
                        "decision": choice,
                        "reviewer": "CLI_Dispatcher",
                        "notes": notes,
                        "modified_action": modified,
                    },
                    thread_id=thread_id,
                )

            print(f"\n🤖 Cloud-Chain Copilot:\n{outcome.get('response', '')}")
    finally:
        shutdown_mcp_client()
