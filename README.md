# Cloud-Chain — Intelligent Cold-Chain Logistics & Fleet Operations Platform

Cloud-Chain is a production-oriented **Agentic AI Control Tower** for cold-chain logistics operations. It evolves beyond basic Text-to-SQL into a **Model Context Protocol (MCP) + stateful LangGraph** architecture with **deterministic SOP compliance validation**, **Human-in-the-Loop (HITL) approval (`interrupt()`)**, **Pinecone RAG**, and **durable SQL Server auditability** over `32,065` legacy fleet telemetry records.

---

## Key Engineering Capabilities

- **3-Server MCP Architecture (`mcp` SDK over `stdio` JSON-RPC):**
  - `fleet-data` ([fleet_server.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/mcp_servers/fleet_server.py)): Parameterized read-only telemetry, temperature trend analysis, aggregate KPIs, and strictly AST/regex-guarded read-only SQL over `FDE_VIEWS.VW_ACTIVE_FLEET`.
  - `corridor-knowledge` ([corridor_knowledge_server.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/mcp_servers/corridor_knowledge_server.py)): Live Open-Meteo weather with retry/backoff, transparent separation of observed weather vs. weather-derived advisories, and Pinecone SOP search with section citations and similarity scores.
  - `operations` ([operations_server.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/mcp_servers/operations_server.py)): Persistent alert creation, human approval/rejection tracking, simulated/auditable execution (`IsSimulated=1`), and operational history retrieval.
- **Stateful LangGraph Orchestration ([orchestrator.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/orchestrator.py)):**
  - Intent routing (`operational_incident`, `analytics_query`, `sop_policy_qa`, `general_chat`).
  - Bounded MCP tool investigation loop + automatic SOP grounding.
  - Deterministic Python SOP rule validation + `0–100` explainable risk scoring ([risk_rules.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/risk_rules.py)).
  - Idempotent alert creation (`prepare_alerts`) + LangGraph `interrupt()` HITL approval gate (`Approve`, `Modify & Approve`, or `Reject`).
- **Database Security & Synthetic Identity Layer ([setup_security_and_view.sql](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/scripts/setup_security_and_view.sql)):**
  - Raw table `dbo.TBL_SC_FLEET_HIST_RAW` is explicitly denied to the agent login (`USR_FDE_RO`).
  - Agent reads only `FDE_VIEWS.VW_ACTIVE_FLEET`, which exposes deterministic synthetic identifiers (`Synthetic_Shipment_ID` / `SYN-SHP-*` and `Synthetic_Vehicle_ID` / `SYN-VEH-*`) derived via SHA-256 since legacy CSV records have no native IDs.
  - Operational alerts/decisions persist to `FDE_VIEWS.OperationalInterventions`; graph/tool traces append to `FDE_VIEWS.AgentAuditLog`.
- **Streamlit Control Tower ([ui.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/ui.py)):**
  - `🛰️ Fleet Overview` (KPIs, threshold explorer, Altair charts, deterministic risk inspector, one-click copilot handoff).
  - `🤖 Dispatch Copilot` (quick scenarios, MCP latency trace viewer, interactive HITL approval card).
  - `📋 Operations & Audit` (durable operational interventions, admin-gated audit log, indexed SOP sources).

---

## Architecture Diagram

```text
Streamlit Control Tower (src/ui.py) / CLI (src/orchestrator.py)
   │
   ▼
LangGraph Operations Workflow (src/orchestrator.py)
   ├── router ──► sop_research / respond (general chat)
   ├── investigate ──► MCPClientManager (stdio JSON-RPC, dynamic tools/list)
   │                      ├── fleet-data MCP ──► fleet_service ──► SQL Server (USR_FDE_RO -> VW_ACTIVE_FLEET)
   │                      └── corridor-knowledge MCP ──► corridor_service ──► Open-Meteo + Pinecone
   ├── risk_assessment (Deterministic SOP v2.4 Rules + Explainable 0-100 Score + AI Summary)
   ├── prepare_alerts ──► operations MCP (PENDING_APPROVAL -> OperationalInterventions)
   ├── approval_gate  ──► LangGraph interrupt() ──► Human Approve / Modify / Reject
   ├── execute_action ──► operations MCP (EXECUTED_SIMULATED + AgentAuditLog)
   └── respond        ──► Grounded Operations Report with SOP Citations
```

---

## End-to-End Demo Scenario (Temperature Violation & HITL)

1. Dispatcher selects **LA Domino Effect** or asks about shipments near Los Angeles (`33.8, -118.1`).
2. `router` classifies intent as `operational_incident`.
3. `investigate` invokes `fleet-data` (`query_fleet_near_location`, `get_vehicle_telemetry_history`) and `corridor-knowledge` (`fetch_corridor_conditions`, `search_compliance_sop`).
4. `risk_assessment` runs `evaluate_telemetry_compliance` & `explain_shipment_risk` (checking fresh perishables `0.0°C–4.0°C`, rising trends, `PRT_CNG_LVL > 7.0`, and `High Risk` + `delay_probability > 0.65`).
5. `prepare_alerts` writes `PENDING_APPROVAL` alert records via `operations` MCP, and `approval_gate` pauses on LangGraph `interrupt()`.
6. Dispatcher approves, modifies, or rejects in the UI; `execute_action` records the decision, executes the simulated operational action (`IsSimulated=1`), logs to SQL Server, and `respond` renders the final cited report.

---

## Local Quickstart (`uv` + Docker SQL Server)

### Prerequisites
- Python `3.14+` and [`uv`](https://docs.astral.sh/uv/)
- Docker Desktop (for local SQL Server 2022) and Microsoft ODBC Driver 18 (or 17) for SQL Server
- API keys in `.env`: `PINECONE_API_KEY`, `NVIDIA_API_KEY` (or local Ollama), plus SQL passwords

### Setup & Run
```powershell
# 1. Copy environment template and fill in credentials
Copy-Item .env.example .env

# 2. Install locked dependencies
uv sync

# 3. Start local SQL Server 2022 container (requires >= 2 GB RAM)
docker compose up -d mssql

# 4. Ingest 32,065 fleet records and initialize views, RBAC, and audit tables
uv run python scripts/ingest_legacy_data.py
uv run python scripts/init_db.py --mode local

# 5. Index SOP compliance documents into Pinecone
uv run python scripts/ingest_sop_pinecone.py

# 6. Verify health and launch Streamlit Control Tower
uv run python -m src.health
uv run streamlit run src/ui.py
```

---

## Testing & Health Checks

```powershell
# Run offline unit tests (no live SQL, Pinecone, or paid LLM calls required)
uv run python -m unittest discover -s tests -v

# Check config, ODBC drivers, SQL connectivity, and Pinecone index health
uv run python -m src.health

# Probe all 3 stdio MCP servers via tools/list
uv run python -m src.health --probe-mcp
```

---

## Zero-Cost Public Deployment

See [docs/DEPLOYMENT.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/docs/DEPLOYMENT.md) for the verified `$0/month, no credit card` deployment architecture (**Streamlit Community Cloud** + **MonsterASP.NET Free MS SQL Server** + **Pinecone Starter / `llama-text-embed-v2`** + **NVIDIA NIM** + **Open-Meteo**), including free-tier limits, cloud SQL initialization (`scripts/init_db.py --mode cloud`), and `Dockerfile` / `docker-compose.yml` usage.

---

## Repository Reference

- Deep technical context for engineers & AI coding agents: [docs/PROJECT_CONTEXT.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/docs/PROJECT_CONTEXT.md)
- Production deployment & hosting trade-offs: [docs/DEPLOYMENT.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/docs/DEPLOYMENT.md)
