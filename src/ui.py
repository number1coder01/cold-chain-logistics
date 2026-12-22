import hmac
import json
import logging
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage, ToolMessage
from sqlalchemy import text

# ==========================================
# 1. IMMEDIATE PATH & ENVIRONMENT RESOLUTION
# ==========================================
st.set_page_config(
    page_title="FDE Supply Chain Dispatch Console",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded"
)

script_dir = Path(__file__).resolve().parent  # points to src/
project_root = script_dir.parent              # climbs to project root

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import get_settings
from src.db import sql_connection
# Import the compiled graph and tools list dynamically
from src.orchestrator import fde_agent

logger = logging.getLogger(__name__)
settings = get_settings()

# ==========================================
# 2. SQL CREDENTIALS MAPPING FROM .ENV
# ==========================================
# Engine for the Agent to write logs using its standard credentials
# 2 views -> 1 => tool uses the view to get the data from db and 
# this one is the func that will use the new table that 
# we created with write access  [LANGFUSE ALTERNATIVE]
def write_audit_log(session_id, node_name, tool_name, content):
    """Silently writes agent execution traces to the SQL audit table using agent permissions."""
    if not settings.sql_agent_password:
        return
    try:
        with sql_connection("agent", settings=settings) as conn:
            conn.execute(text("""
                INSERT INTO FDE_VIEWS.AgentAuditLog (SessionID, NodeExecuted, ToolName, Content)
                VALUES (:session_id, :node_name, :tool_name, :content)
            """), {
                "session_id": session_id,
                "node_name": node_name,
                "tool_name": tool_name,
                "content": content
            })
            conn.commit()
    except Exception as e:
        logger.warning("Audit Log Failed (Silent): %s", e)

# ==========================================
# 3. PAGE CONFIGURATION & ENTERPRISE THEME
# ==========================================

st.markdown("""
<style>
    .stApp { background-color: #0B0E14; color: #E2E8F0; }
    div[data-testid="stSidebar"] { background-color: #111622; border-right: 1px solid #1E293B; }
    .stMarkdown code { background-color: #1E293B !important; color: #38BDF8 !important; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. MULTI-USER STATE & THREAD MANAGEMENT
# ==========================================
# multi users ke case mei create different sessions so that 
# memory for each is different 
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

if "admin_audit_df" not in st.session_state:
    st.session_state.admin_audit_df = None

thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ==========================================
# 5. SIDEBAR NAVIGATION & METADATA
# ==========================================
with st.sidebar:
    st.image(str(script_dir / "image_L25X5q.png") if (script_dir / "image_L25X5q.png").exists() else "https://cdn-icons-png.flaticon.com/512/2830/2830305.png", width=65)
    st.title("FDE Command Center")
    
    app_mode = st.radio("System Mode", ["🧊 Dispatch Console", "🛡️ Security & Audit Logs"])
    
    st.markdown("---")
    st.caption(f"Session Token: `{st.session_state.thread_id[:8]}...`")
    st.markdown(f"**Reasoning Architecture:** `{settings.normalized_agent_llm}`")
    st.markdown(f"**Embeddings Mode:** `{settings.normalized_embeddings_model}`")
    
    st.markdown("---")
    if st.button("🗑️ Purge Dispatch Workspace Session", use_container_width=True):
        st.session_state.ui_messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# ==========================================
# 6. VIEW ROUTING (DISPATCH VS AUDIT)
# ==========================================

if app_mode == "🧊 Dispatch Console":
    # ------------------------------------------
    # TAB 1: CHAT UI & AGENT EXECUTION
    # ------------------------------------------
    st.title("Cold-Chain Incident Control Dashboard")
    st.caption("Production Data Engineering Pipeline • Real-Time Decision Optimization Platform")

    for entry in st.session_state.ui_messages:
        with st.chat_message(entry["role"], avatar="👤" if entry["role"] == "user" else "🤖"):
            if "traces" in entry:
                for trace in entry["traces"]:
                    if trace["type"] == "tool_input":
                        st.markdown(f"**⚡ Intent Recognized:** `{trace['name']}`")
                        with st.expander(f"📥 View Generated Input ({trace['name']})", expanded=False):
                            st.json(trace["args"])
                    elif trace["type"] == "tool_output":
                        with st.expander(f"📤 View Raw Output ({trace['name']})", expanded=False):
                            st.code(trace["content"], language="text")
            st.markdown(entry["content"])

    if user_input := st.chat_input("Query fleet telemetry, corridor updates, or compliance thresholds..."):
        
        st.session_state.ui_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🤖"):
            final_response = ""
            current_traces = [] 
            
            with st.status("🧠 Initializing Core Reasoner Node...", expanded=True) as status:
                try:
                    events = fde_agent.stream(
                        {"messages": [HumanMessage(content=user_input)]}, 
                        config=thread_config,
                        stream_mode="updates"
                    )
                    
                    for event in events:
                        for node_name, node_state in event.items():
                            
                            if node_name == "reasoner":
                                latest_msg = node_state["messages"][-1]
                                
                                # A. Intercept Tool Call Requests (Inputs)
                                if hasattr(latest_msg, "tool_calls") and latest_msg.tool_calls:
                                    status.update(label="🧠 Agent generated tool parameters...")
                                    for tool_call in latest_msg.tool_calls:
                                        st.markdown(f"**⚡ Intent Recognized:** `{tool_call['name']}`")
                                        with st.expander(f"📥 View Generated Input ({tool_call['name']})", expanded=False):
                                            st.json(tool_call['args'])
                                        
                                        current_traces.append({
                                            "type": "tool_input",
                                            "name": tool_call['name'],
                                            "args": tool_call['args']
                                        })
                                        
                                        write_audit_log(
                                            session_id=st.session_state.thread_id,
                                            node_name="reasoner",
                                            tool_name=tool_call['name'],
                                            content=json.dumps(tool_call['args'])
                                        )
                                
                                # B. Intercept Final Generation
                                if latest_msg.content:
                                    final_response = latest_msg.content
                                    status.update(label="📝 Generating Operational Resolution Report...")
                                    
                                    write_audit_log(
                                        session_id=st.session_state.thread_id,
                                        node_name="reasoner_final",
                                        tool_name="LLM Text Synthesis",
                                        content=final_response
                                    )
                                    
                            elif node_name == "tools":
                                status.update(label="🔧 Executing Enterprise Subsystem Tools...")
                                for msg in node_state.get("messages", []):
                                    if isinstance(msg, ToolMessage):
                                        with st.expander(f"📤 View Raw Output ({msg.name})", expanded=False):
                                            st.code(msg.content, language="text")
                                            
                                        current_traces.append({
                                            "type": "tool_output",
                                            "name": msg.name,
                                            "content": msg.content
                                        })
                                        
                                        write_audit_log(
                                            session_id=st.session_state.thread_id,
                                            node_name="tools",
                                            tool_name=msg.name,
                                            content=msg.content
                                        )
                    
                    status.update(label="Incident Matrix Evaluation Complete", state="complete", expanded=False)
                except Exception as exc:
                    logger.exception("Agent execution error during UI dispatch turn")
                    status.update(label="Execution Failed", state="error", expanded=False)
                    final_response = f"⚠️ Agent Execution Error: {exc}"
                
            if final_response:
                st.markdown(final_response)
                st.session_state.ui_messages.append({
                    "role": "assistant",
                    "content": final_response,
                    "traces": current_traces
                })
            else:
                error_fallback = "⚠️ Execution Timeout: System engine encountered an unresolved processing edge case."
                st.error(error_fallback)


elif app_mode == "🛡️ Security & Audit Logs":
    # ------------------------------------------
    # TAB 2: AUDIT LOG VIEWER (REQUIRES ADMIN CREDENTIALS FROM .ENV OR INPUT)
    # ------------------------------------------
    st.title("🛡️ Enterprise Agent Audit Trail")
    st.caption("Secure database inspection of FDE_VIEWS.AgentAuditLog")
    
    st.markdown("### Database Authorization Gate")
    st.markdown("Enter high-privilege administrative credentials (defined in `.env` as `SQL_ADMIN_USER`) to query audit logs.")

    def _fetch_audit_logs() -> pd.DataFrame:
        # Build an isolated admin connection string for viewing data
        with sql_connection("admin", settings=settings) as conn:
            query = """
                SELECT LogID, Timestamp, SessionID, NodeExecuted, ToolName, Content 
                FROM FDE_VIEWS.AgentAuditLog 
                ORDER BY Timestamp DESC
            """
            return pd.read_sql(query, conn)

    if not st.session_state.admin_authenticated:
        with st.form("admin_auth_form"):
            col1, col2 = st.columns(2)
            with col1:
                input_user = st.text_input("Admin Username", value=settings.sql_admin_user or "")
            with col2:
                input_pass = st.text_input("Admin Password", type="password", value="")

            submit_admin = st.form_submit_button("Authenticate & Load Logs", use_container_width=True)

        if submit_admin:
            expected_admin_user = (settings.sql_admin_user or "").strip()
            expected_admin_pass = (
                settings.sql_admin_password.get_secret_value()
                if settings.sql_admin_password
                else ""
            )

            if not expected_admin_user or not expected_admin_pass:
                st.error("❌ Administrator credentials are not configured in .env.")
            elif (
                hmac.compare_digest(input_user or "", expected_admin_user)
                and hmac.compare_digest(input_pass or "", expected_admin_pass)
            ):
                try:
                    st.session_state.admin_audit_df = _fetch_audit_logs()
                    st.session_state.admin_authenticated = True
                    st.rerun()
                except Exception as e:
                    st.error(f"Database Query Failed: {e}")
            else:
                st.error("❌ Invalid Administrator Credentials.")
    else:
        col_status, col_refresh, col_lock = st.columns([6, 1.5, 1.5])
        with col_status:
            st.success("✅ Authenticated as Admin.")
        with col_refresh:
            if st.button("🔄 Refresh", use_container_width=True):
                try:
                    st.session_state.admin_audit_df = _fetch_audit_logs()
                except Exception as e:
                    st.error(f"Database Query Failed: {e}")
        with col_lock:
            if st.button("🔒 Lock Logs", use_container_width=True):
                st.session_state.admin_authenticated = False
                st.session_state.admin_audit_df = None
                st.rerun()

        df = st.session_state.admin_audit_df
        if df is not None and not df.empty:
            st.dataframe(
                df,
                column_config={
                    "LogID": st.column_config.NumberColumn("ID", format="%d"),
                    "Timestamp": st.column_config.DatetimeColumn("Execution Time", format="DD/MM/YYYY-h:mm a"),
                    "SessionID": "Session Token",
                    "NodeExecuted": "Graph Node",
                    "ToolName": "Tool Triggered",
                    "Content": "Raw Payload Data"
                },
                hide_index=True,
                use_container_width=True,
                height=600
            )
        else:
            st.info("No audit logs found in the database. Run a query in the Dispatch Console first.")
