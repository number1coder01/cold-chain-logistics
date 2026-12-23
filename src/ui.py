"""Cloud-Chain Operations Control Tower — Streamlit Frontend."""

from __future__ import annotations

import hmac
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cloud-Chain | Cold-Chain Operations Control Tower",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 1. IMMEDIATE PATH & ENVIRONMENT RESOLUTION
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent # points to src/
PROJECT_ROOT = SCRIPT_DIR.parent # climbs to project root
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.embeddings import get_embedding_spec
from src.health import run_health_checks
from src.mcp_client import MCP_SERVER_REGISTRY
# Import the compiled graph and tools list dynamically
from src.orchestrator import resume_workflow_turn, run_workflow_turn
from src.risk_rules import TelemetrySnapshot, explain_shipment_risk
from src.services import corridor_service, fleet_service, operations_service

logger = logging.getLogger(__name__)
settings = get_settings()

# ==========================================
# 2. SQL CREDENTIALS MAPPING FROM .ENV
# ==========================================
# Engine for the Agent to write logs using its standard credentials
# (Managed centrally in src/db.py via sql_connection("agent"))
# 2 views -> 1 => tool uses the view to get the data from db and 
# this one is the func that will use the new table that 
# we created with write access  [LANGFUSE ALTERNATIVE]
# (Implemented in src/services/operations_service.py -> write_audit_event)

# ==========================================
# 3. PAGE CONFIGURATION & ENTERPRISE THEME
# ==========================================
st.markdown(
    """
<style>
    .stApp { background-color: #0B0E14; color: #E2E8F0; }
    div[data-testid="stSidebar"] { background-color: #111622; border-right: 1px solid #1E293B; }
    .stMarkdown code { background-color: #1E293B !important; color: #38BDF8 !important; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 12px 14px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 4. MULTI-USER STATE & THREAD MANAGEMENT
# ==========================================
# multi users ke case mei create different sessions so that 
# memory for each is different 
def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "thread_id": str(uuid.uuid4()),
        "ui_messages": [],
        "pending_interrupt": None,
        "pending_turn_traces": [],
        "pending_turn_state": None,
        "queued_prompt": None,
        "app_mode": "🛰️ Fleet Overview",
        "admin_authenticated": False,
        "admin_audit_records": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_data(ttl=30, show_spinner=False)
def _cached_fleet_summary() -> dict[str, Any]:
    try:
        return fleet_service.get_fleet_summary_metrics()
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


@st.cache_data(ttl=30, show_spinner=False)
def _cached_at_risk_shipments(
    temp_threshold_c: float,
    port_threshold: float,
    delay_threshold: float,
    limit: int,
) -> dict[str, Any]:
    try:
        return fleet_service.get_at_risk_shipments(
            temp_threshold_c=temp_threshold_c,
            port_congestion_threshold=port_threshold,
            min_delay_probability=delay_threshold,
            limit=limit,
        )
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _extract_turn_traces(state: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not state:
        return []
    turn_id = state.get("turn_id")
    traces = state.get("execution_trace") or []
    if turn_id:
        filtered = [t for t in traces if t.get("turn_id") == turn_id]
        if filtered:
            return filtered
    return list(traces)


def _render_trace_details(
    traces: list[dict[str, Any]],
    risk_assessment: dict[str, Any] | None = None,
    sop_matches: list[dict[str, Any]] | None = None,
    execution_results: list[dict[str, Any]] | None = None,
    intent: str | None = None,
) -> None:
    if not any([traces, risk_assessment, sop_matches, execution_results]):
        return

    with st.expander("🔍 Execution Trace, MCP Calls & Deterministic Risk Details", expanded=False):
        if intent:
            st.caption(f"Classified Workflow Intent: `{intent}`")

        if traces:
            trace_df = pd.DataFrame(
                [
                    {
                        "Node": t.get("node", ""),
                        "MCP Server / Engine": t.get("server", ""),
                        "Tool / Operation": t.get("tool", ""),
                        "Status": t.get("status", ""),
                        "Latency (ms)": t.get("duration_ms", 0.0),
                        "Summary": t.get("summary", ""),
                    }
                    for t in traces
                ]
            )
            st.dataframe(trace_df, hide_index=True, use_container_width=True)

        if risk_assessment and risk_assessment.get("evaluations"):
            st.markdown("**Deterministic SOP Compliance & Risk Breakdown**")
            for ev in risk_assessment["evaluations"][:3]:
                st.markdown(
                    f"- `{ev.get('synthetic_shipment_id')}` "
                    f"(Vehicle `{ev.get('synthetic_vehicle_id')}`) — "
                    f"Score: **{ev.get('risk_score', 0)}/100** (`{ev.get('health_status')}`) | "
                    f"{ev.get('explanation', '')}"
                )

        if sop_matches:
            st.markdown("**SOP Citations Retrieved**")
            for m in sop_matches[:4]:
                st.markdown(
                    f"- **{m.get('citation', m.get('source_file', 'SOP'))}** "
                    f"(Score: `{m.get('score')}`, Confidence: `{m.get('confidence', 'N/A')}`)"
                )

        if execution_results:
            st.markdown("**Operational Execution Outcomes (`IsSimulated=1`)**")
            for res in execution_results:
                st.info(
                    f"`{res.get('alert_code', 'N/A')}` → **{res.get('execution_status', res.get('status', ''))}**: "
                    f"{res.get('outcome', '')}"
                )


# ==========================================
# 5. SIDEBAR NAVIGATION & METADATA
# ==========================================
def _render_sidebar() -> None:
    emb_spec = get_embedding_spec(settings)
    with st.sidebar:
        logo_path = SCRIPT_DIR / "image_L25X5q.png"
        st.image(
            str(logo_path)
            if logo_path.exists()
            else "https://cdn-icons-png.flaticon.com/512/2830/2830305.png",
            width=60,
        )
        st.title("Cloud-Chain Control")
        st.caption("Cold-Chain Agentic Operations")

        modes = [
            "🛰️ Fleet Overview",
            "🤖 Dispatch Copilot",
            "📋 Operations & Audit",
        ]
        selected_mode = st.radio("Workspace View", modes, key="app_mode")

        st.markdown("---")
        st.markdown("**Platform Runtime**")
        st.caption(f"Session: `{st.session_state.thread_id[:8]}...`")
        st.caption(f"LLM: `{settings.normalized_agent_llm}` (`{settings.nvidia_model if settings.normalized_agent_llm == 'NVIDIA' else settings.ollama_model}`)")
        st.caption(f"Embeddings: `{emb_spec.mode}` → `{emb_spec.index_name}`")
        st.caption(f"MCP Servers: `{', '.join(MCP_SERVER_REGISTRY.keys())}`")

        summary_probe = _cached_fleet_summary()
        if summary_probe.get("status") == "ok":
            st.success(f"SQL View Online ({settings.sql_server_host}:{settings.sql_server_port})")
        else:
            st.warning("SQL Telemetry Offline / Unreachable")

        with st.expander("🩺 System Health Check", expanded=False):
            if st.button("Run Health Diagnostics", use_container_width=True):
                st.session_state["last_health_report"] = run_health_checks(include_external=True)
            health_report = st.session_state.get("last_health_report")
            if health_report:
                st.caption(f"Overall Status: `{health_report['status'].upper()}`")
                st.json(health_report["checks"])

        st.markdown("---")
        if st.button("🗑️ Reset Copilot Session", use_container_width=True):
            st.session_state.ui_messages = []
            st.session_state.pending_interrupt = None
            st.session_state.pending_turn_traces = []
            st.session_state.pending_turn_state = None
            st.session_state.queued_prompt = None
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()


def _render_fleet_overview() -> None:
    st.title("🛰️ Fleet Overview & Temperature Anomaly Monitor")
    st.caption(
        "Real-time operational metrics from `FDE_VIEWS.VW_ACTIVE_FLEET` • "
        "Notice: `SYN-SHP-*` and `SYN-VEH-*` are deterministic synthetic identifiers derived from legacy rows."
    )

    col_ctrl, _ = st.columns([1.5, 5])
    with col_ctrl:
        if st.button("🔄 Refresh Telemetry", use_container_width=True):
            _cached_fleet_summary.clear()
            _cached_at_risk_shipments.clear()
            st.rerun()

    summary_res = _cached_fleet_summary()
    if summary_res.get("status") != "ok":
        st.error(
            f"Could not connect to SQL Server (`FDE_VIEWS.VW_ACTIVE_FLEET`): {summary_res.get('error')}\n\n"
            "Ensure Docker SQL Server is running and `uv run python scripts/init_db.py` has been executed."
        )
        return

    metrics = summary_res.get("metrics") or {}
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Telemetry Records", f"{int(metrics.get('Total_Records') or 0):,}")
    k2.metric("Critical Temp (>4.0°C)", f"{int(metrics.get('Temp_Breach_Over_4C_Count') or 0):,}")
    k3.metric("Warm Watch (2.5–4.0°C)", f"{int(metrics.get('Approaching_Breach_2_5_To_4C_Count') or 0):,}")
    k4.metric("Port Congestion (>7.0)", f"{int(metrics.get('Port_Congestion_Over_7_Count') or 0):,}")
    k5.metric("High Risk Records", f"{int(metrics.get('High_Risk_Count') or 0):,}")

    st.markdown("---")
    st.subheader("🚨 At-Risk & Anomaly Explorer")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        temp_thresh = st.slider("Temp Threshold (°C)", min_value=-5.0, max_value=20.0, value=4.0, step=0.5)
    with f2:
        port_thresh = st.slider("Port Congestion >", min_value=0.0, max_value=10.0, value=7.0, step=0.5)
    with f3:
        delay_thresh = st.slider("High-Risk Delay Prob >", min_value=0.0, max_value=1.0, value=0.65, step=0.05)
    with f4:
        row_limit = st.selectbox("Max Rows", options=[10, 15, 25], index=1)

    risk_res = _cached_at_risk_shipments(temp_thresh, port_thresh, delay_thresh, int(row_limit))
    records = risk_res.get("records") or []
    if not records:
        st.info("No records match the current anomaly thresholds.")
        return

    df = pd.DataFrame(records)
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Temperature Profile vs. 4.0°C SOP Ceiling**")
        temp_chart = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("Synthetic_Shipment_ID:N", sort="-y", title="Synthetic Shipment"),
                y=alt.Y("Current_Temperature_C:Q", title="IoT Temp (°C)"),
                color=alt.condition(
                    alt.datum.Current_Temperature_C > 4.0,
                    alt.value("#EF4444"),
                    alt.value("#38BDF8"),
                ),
                tooltip=[
                    "Synthetic_Shipment_ID",
                    "Synthetic_Vehicle_ID",
                    "Current_Temperature_C",
                    "Port_Congestion_Level",
                    "Delay_Probability",
                    "Risk_Classification",
                ],
            )
            .properties(height=260)
        )
        rule = alt.Chart(pd.DataFrame({"y": [4.0]})).mark_rule(color="#F59E0B", strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(temp_chart + rule, use_container_width=True)

    with chart_col2:
        st.markdown("**Risk Classification Breakdown (Sample)**")
        risk_counts = df["Risk_Classification"].value_counts().reset_index()
        risk_counts.columns = ["Risk_Classification", "Count"]
        rc_chart = (
            alt.Chart(risk_counts)
            .mark_bar()
            .encode(
                x=alt.X("Risk_Classification:N", title="Classification"),
                y=alt.Y("Count:Q", title="Records"),
                color=alt.Color("Risk_Classification:N", legend=None),
                tooltip=["Risk_Classification", "Count"],
            )
            .properties(height=260)
        )
        st.altair_chart(rc_chart, use_container_width=True)

    st.dataframe(
        df[
            [
                "Synthetic_Shipment_ID",
                "Synthetic_Vehicle_ID",
                "Timestamp",
                "Latitude",
                "Longitude",
                "Current_Temperature_C",
                "Port_Congestion_Level",
                "Delay_Probability",
                "Risk_Classification",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("### 🧠 Deterministic Shipment Risk Inspector")
    selected_id = st.selectbox(
        "Inspect Synthetic Shipment",
        options=[r["Synthetic_Shipment_ID"] for r in records],
    )
    selected_row = next(r for r in records if r["Synthetic_Shipment_ID"] == selected_id)
    snap = TelemetrySnapshot(
        synthetic_shipment_id=selected_row.get("Synthetic_Shipment_ID"),
        synthetic_vehicle_id=selected_row.get("Synthetic_Vehicle_ID"),
        latitude=selected_row.get("Latitude"),
        longitude=selected_row.get("Longitude"),
        current_temperature_c=float(selected_row.get("Current_Temperature_C") or 0.0),
        port_congestion_level=float(selected_row.get("Port_Congestion_Level") or 0.0),
        delay_probability=min(1.0, max(0.0, float(selected_row.get("Delay_Probability") or 0.0))),
        risk_classification=str(selected_row.get("Risk_Classification") or "Low Risk"),
    )
    explained = explain_shipment_risk(snap)

    c1, c2, c3 = st.columns([1.2, 3, 1.5])
    with c1:
        st.metric("Composite Risk Score", f"{explained['risk_score']}/100", delta=explained["health_status"])
    with c2:
        st.markdown(f"**Explanation:** {explained['explanation']}")
        if explained["violations"]:
            st.caption(f"SOP Citation: {explained['violations'][0]['sop_citation']}")
    with c3:
        has_pending = st.session_state.pending_interrupt is not None
        if st.button("🔎 Investigate in Copilot", use_container_width=True, disabled=has_pending):
            lat = selected_row.get("Latitude")
            lon = selected_row.get("Longitude")
            st.session_state.queued_prompt = (
                f"Investigate synthetic shipment {selected_id} (vehicle {selected_row.get('Synthetic_Vehicle_ID')}) "
                f"near Latitude {lat}, Longitude {lon}. Check temperature trends, local weather, and SOP compliance, "
                "and recommend any required intervention."
            )
            st.session_state.app_mode = "🤖 Dispatch Copilot"
            st.rerun()
        if has_pending:
            st.caption("Resolve pending HITL approval in Copilot first.")


def _render_hitl_approval_card(interrupt_payload: dict[str, Any]) -> None:
    st.warning("⚠️ **Human-in-the-Loop Approval Required (`LangGraph interrupt`)**")
    st.markdown(
        f"**Severity:** `{interrupt_payload.get('overall_severity', 'HIGH')}` | "
        f"**Max Risk Score:** `{interrupt_payload.get('max_risk_score', 'N/A')}/100`"
    )
    if interrupt_payload.get("risk_summary"):
        st.markdown(f"**Risk Summary:** {interrupt_payload['risk_summary']}")

    alerts = interrupt_payload.get("pending_alerts") or []
    for alert in alerts:
        with st.container(border=True):
            st.markdown(
                f"**Alert `{alert.get('alert_code')}`** — `{alert.get('action_type')}` "
                f"(`{alert.get('severity')}`) | "
                f"Target: `{alert.get('synthetic_shipment_id') or 'Fleet'}` / `{alert.get('synthetic_vehicle_id') or 'N/A'}`"
            )
            st.markdown(f"**Proposed Action (Simulated):** {alert.get('proposed_action')}")
            st.caption(f"Rationale: {alert.get('rationale')} | SOP: {alert.get('sop_citation')}")

    with st.form("hitl_approval_form"):
        col_rev, col_notes = st.columns([1.2, 2.8])
        with col_rev:
            reviewer = st.text_input("Dispatcher / Reviewer", value="Shift_Dispatcher")
        with col_notes:
            notes = st.text_input("Approval / Rejection Notes", value="")
        modified_action = st.text_area(
            "Optional Modified Action Text (used if clicking Modify & Approve)",
            value="",
            height=70,
        )

        b1, b2, b3 = st.columns(3)
        approve_clicked = b1.form_submit_button("✅ Approve & Execute (Simulated)", use_container_width=True)
        modify_clicked = b2.form_submit_button("✏️ Modify & Approve", use_container_width=True)
        reject_clicked = b3.form_submit_button("❌ Reject Action", use_container_width=True)

    decision_payload: dict[str, Any] | None = None
    if approve_clicked:
        decision_payload = {"decision": "approved", "reviewer": reviewer, "notes": notes}
    elif modify_clicked:
        if not modified_action.strip():
            st.error("Enter modified action instructions before clicking Modify & Approve.")
            return
        decision_payload = {
            "decision": "modified_and_approved",
            "reviewer": reviewer,
            "notes": notes,
            "modified_action": modified_action.strip(),
        }
    elif reject_clicked:
        decision_payload = {"decision": "rejected", "reviewer": reviewer, "notes": notes}

    if decision_payload is not None:
        with st.spinner("Recording decision and executing approved operations via MCP..."):
            outcome = resume_workflow_turn(
                decision_payload=decision_payload,
                thread_id=st.session_state.thread_id,
            )
        st.session_state.pending_interrupt = outcome.get("interrupt") if outcome["status"] == "interrupted" else None
        if outcome["status"] == "completed":
            state = outcome.get("state") or {}
            traces = _extract_turn_traces(state)
            response_text = outcome.get("response") or ""
            st.session_state.ui_messages.append(
                {
                    "role": "assistant",
                    "content": response_text,
                    "traces": traces,
                    "risk_assessment": state.get("risk_assessment"),
                    "sop_matches": state.get("sop_matches"),
                    "execution_results": state.get("execution_results"),
                    "intent": state.get("intent"),
                }
            )
            st.session_state.pending_turn_traces = []
            st.session_state.pending_turn_state = None
        st.rerun()


def _execute_copilot_prompt(user_input: str) -> None:
    st.session_state.ui_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # ------------------------------------------
    # TAB 1: CHAT UI & AGENT EXECUTION
    # ------------------------------------------
    with st.chat_message("assistant", avatar="🤖"):
        with st.status("🧠 Orchestrating MCP Servers & LangGraph Workflow...", expanded=True) as status:
            try:
                outcome = run_workflow_turn(
                    user_input=user_input,
                    thread_id=st.session_state.thread_id,
                )
                state = outcome.get("state") or {}
                traces = _extract_turn_traces(state)

                if outcome["status"] == "interrupted":
                    status.update(label="⏸️ Paused at Human-in-the-Loop Approval Gate", state="complete", expanded=False)
                    st.session_state.pending_interrupt = outcome["interrupt"]
                    st.session_state.pending_turn_traces = traces
                    st.session_state.pending_turn_state = state
                    st.rerun()
                else:
                    status.update(label="✅ Workflow Complete", state="complete", expanded=False)
                    # A. Intercept Tool Call Requests (Inputs) & Outputs via MCP traces
                    final_text = outcome.get("response") or "Workflow completed with empty response."
                    _render_trace_details(
                        traces=traces,
                        risk_assessment=state.get("risk_assessment"),
                        sop_matches=state.get("sop_matches"),
                        execution_results=state.get("execution_results"),
                        intent=state.get("intent"),
                    )
                    # B. Intercept Final Generation
                    st.markdown(final_text)
                    st.session_state.ui_messages.append(
                        {
                            "role": "assistant",
                            "content": final_text,
                            "traces": traces,
                            "risk_assessment": state.get("risk_assessment"),
                            "sop_matches": state.get("sop_matches"),
                            "execution_results": state.get("execution_results"),
                            "intent": state.get("intent"),
                        }
                    )
            except Exception as exc:
                logger.exception("Copilot workflow execution failed")
                status.update(label="Execution Failed", state="error", expanded=False)
                err_msg = f"⚠️ Workflow Execution Error: {exc}"
                st.error(err_msg)
                st.session_state.ui_messages.append({"role": "assistant", "content": err_msg})


def _render_dispatch_copilot() -> None:
    st.title("🤖 Cold-Chain Dispatch Copilot & HITL Gate")
    st.caption("LangGraph Stateful Workflow • 3-Server MCP Architecture (`fleet-data`, `corridor-knowledge`, `operations`)")

    # Quick demo scenario buttons
    st.markdown("**Quick Scenarios**")
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("🌡️ LA Domino Effect", use_container_width=True, disabled=st.session_state.pending_interrupt is not None):
        st.session_state.queued_prompt = (
            "Find active shipments near Los Angeles (Latitude ~33.8, Longitude ~-118.1), "
            "check temperature trends and local weather, and evaluate if cargo temperatures violate the SOP."
        )
    if q2.button("📈 Approaching Breach Trend", use_container_width=True, disabled=st.session_state.pending_interrupt is not None):
        st.session_state.queued_prompt = (
            "Inspect vehicles with rising or borderline temperatures approaching the 4.0°C fresh perishable threshold, "
            "check corridor risk and SOP rules, and recommend preventive interventions."
        )
    if q3.button("📘 Tier 1 vs Tier 2 SOP", use_container_width=True, disabled=st.session_state.pending_interrupt is not None):
        st.session_state.queued_prompt = (
            "Explain the difference between Tier 1 and Tier 2 escalation under our cold-chain SOP."
        )
    if q4.button("📊 Fleet Health Summary", use_container_width=True, disabled=st.session_state.pending_interrupt is not None):
        st.session_state.queued_prompt = "Summarize overall fleet health, breach counts, and port congestion metrics."

    for entry in st.session_state.ui_messages:
        with st.chat_message(entry["role"], avatar="👤" if entry["role"] == "user" else "🤖"):
            if entry["role"] == "assistant":
                _render_trace_details(
                    traces=entry.get("traces") or [],
                    risk_assessment=entry.get("risk_assessment"),
                    sop_matches=entry.get("sop_matches"),
                    execution_results=entry.get("execution_results"),
                    intent=entry.get("intent"),
                )
            st.markdown(entry["content"])

    if st.session_state.pending_interrupt is not None:
        pending_state = st.session_state.pending_turn_state or {}
        if st.session_state.pending_turn_traces:
            _render_trace_details(
                traces=st.session_state.pending_turn_traces,
                risk_assessment=pending_state.get("risk_assessment"),
                sop_matches=pending_state.get("sop_matches"),
                intent=pending_state.get("intent"),
            )
        _render_hitl_approval_card(st.session_state.pending_interrupt)
        return

    queued = st.session_state.pop("queued_prompt", None)
    chat_input = st.chat_input("Ask about fleet telemetry, temperature trends, corridor weather, or SOP compliance...")
    prompt_to_run = queued or chat_input
    if prompt_to_run:
        _execute_copilot_prompt(prompt_to_run)


def _render_operations_and_audit() -> None:
    st.title("📋 Operational Decisions & Security Audit Trail")
    st.caption("Durable operational interventions (`FDE_VIEWS.OperationalInterventions`) and restricted audit traces (`FDE_VIEWS.AgentAuditLog`)")

    tab_ops, tab_audit, tab_sop = st.tabs(
        ["✅ Operational Interventions", "🛡️ Admin Security Audit Log", "📚 Indexed SOP Corpus"]
    )

    with tab_ops:
        c_filter, c_btn = st.columns([2, 1])
        with c_filter:
            status_opt = st.selectbox(
                "Filter by Status",
                ["ALL", "PENDING_APPROVAL", "APPROVED", "MODIFIED_AND_APPROVED", "EXECUTED_SIMULATED", "REJECTED"],
            )
        with c_btn:
            st.write("")
            st.button("🔄 Reload Operational History", use_container_width=True)

        history_res = operations_service.get_operational_history(
            limit=50,
            status_filter=None if status_opt == "ALL" else status_opt,
        )
        st.caption(f"Storage Source: `{history_res.get('source', 'unknown')}`")
        ops_records = history_res.get("records") or []
        if ops_records:
            ops_df = pd.DataFrame(ops_records)
            st.dataframe(ops_df, hide_index=True, use_container_width=True, height=480)
        else:
            st.info("No operational intervention records found yet. Trigger an incident in Dispatch Copilot to create auditable alerts.")

    # ------------------------------------------
    # TAB 2: AUDIT LOG VIEWER (REQUIRES ADMIN CREDENTIALS FROM .ENV OR INPUT)
    # ------------------------------------------
    with tab_audit:
        st.markdown("### Database Authorization Gate (`FDE_VIEWS.AgentAuditLog`)")
        st.markdown("Enter administrative credentials (`SQL_ADMIN_USER`) to inspect raw graph/tool audit traces.")

        if not st.session_state.admin_authenticated:
            with st.form("admin_auth_form"):
                col1, col2 = st.columns(2)
                with col1:
                    input_user = st.text_input("Admin Username", value=settings.sql_admin_user or "")
                with col2:
                    input_pass = st.text_input("Admin Password", type="password", value="")
                submit_admin = st.form_submit_button("Authenticate & Load Audit Logs", use_container_width=True)

            if submit_admin:
                expected_user = (settings.sql_admin_user or "").strip()
                expected_pass = (
                    settings.sql_admin_password.get_secret_value()
                    if settings.sql_admin_password
                    else ""
                )
                if not expected_user or not expected_pass:
                    st.error("❌ Administrator credentials are not configured in `.env`.")
                elif (
                    hmac.compare_digest(input_user or "", expected_user)
                    and hmac.compare_digest(input_pass or "", expected_pass)
                ):
                    try:
                        # Build an isolated admin connection string for viewing data (via sql_connection("admin"))
                        audit_res = operations_service.get_audit_history(limit=100, settings=settings)
                        st.session_state.admin_audit_records = audit_res.get("records") or []
                        st.session_state.admin_authenticated = True
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Database Query Failed: {exc}")
                else:
                    st.error("❌ Invalid Administrator Credentials.")
        else:
            c1, c2, c3 = st.columns([6, 1.5, 1.5])
            c1.success("✅ Authenticated as Admin.")
            if c2.button("🔄 Refresh", use_container_width=True):
                try:
                    audit_res = operations_service.get_audit_history(limit=100, settings=settings)
                    st.session_state.admin_audit_records = audit_res.get("records") or []
                except Exception as exc:
                    st.error(f"Database Query Failed: {exc}")
            if c3.button("🔒 Lock Logs", use_container_width=True):
                st.session_state.admin_authenticated = False
                st.session_state.admin_audit_records = None
                st.rerun()

            records = st.session_state.admin_audit_records or []
            if records:
                st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True, height=520)
            else:
                st.info("No audit records found in `FDE_VIEWS.AgentAuditLog`.")

    with tab_sop:
        sop_info = corridor_service.list_sop_sources()
        sources = sop_info.get("sources") or []
        if sources:
            st.dataframe(pd.DataFrame(sources), hide_index=True, use_container_width=True)
            st.caption("Run `uv run python scripts/ingest_sop_pinecone.py` whenever policy markdown/PDF files change to update Pinecone vectors.")
        else:
            st.info("No policy files found in `data/policy/`.")


# ==========================================
# 6. VIEW ROUTING (DISPATCH VS AUDIT)
# ==========================================
def main() -> None:
    _init_session_state()
    _render_sidebar()

    if st.session_state.app_mode == "🛰️ Fleet Overview":
        _render_fleet_overview()
    elif st.session_state.app_mode == "🤖 Dispatch Copilot":
        _render_dispatch_copilot()
    else:
        _render_operations_and_audit()


if __name__ == "__main__":
    main()
