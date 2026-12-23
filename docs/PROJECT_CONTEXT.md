# Cloud-Chain — Project Context & Engineering Reference

> **Purpose of this document:** Primary technical onboarding and architectural reference for future AI coding agents and engineers working on **Cloud-Chain (Intelligent Cold-Chain Logistics & Fleet Operations Platform)**.  
> **Last updated:** 2026-12-22 (Phases 1–5 implemented).  
> **Status legend used throughout:**
> - **Implemented (Verified):** Directly observed in code and verified by inspection/checks.
> - **Implemented (Pending Live Run):** Implemented in code; requires live DB/cloud setup or user-triggered testing.
> - **Historical Baseline:** Notes describing the pre-Phase 2 prototype (kept below for context where helpful).

---

## 1. Project Overview

### Purpose & Problem Statement
Cold-chain logistics operators face high spoilage risk and SLA violations when refrigerated shipments drift outside temperature thresholds (e.g., fresh perishables exceeding `4.0°C`) or hit severe port/route congestion. Currently, dispatchers manually correlate legacy fleet telemetry in SQL Server, external weather/corridor conditions, and Standard Operating Procedures (SOPs).

### Goals & Intended Capabilities
Cloud-Chain aims to evolve from a prototype conversational SQL/RAG assistant into a production-oriented Agentic AI fleet operations platform that provides:
- **Secure Telemetry Intelligence:** Controlled read-only analytics over fleet telemetry without exposing raw legacy tables or unrestricted SQL writes to an LLM.
- **Corridor & Environmental Correlation:** Live weather retrieval correlated with vehicle GPS coordinates and route/port risk indicators.
- **SOP-Grounded Compliance Reasoning:** Retrieval-Augmented Generation (RAG) over cold-chain SOPs with source attribution.
- **Structured Agentic Orchestration (Target):** Evolving from a single ReAct loop to a stateful LangGraph + MCP architecture with deterministic business-rule validation, Human-in-the-Loop (HITL) approval (`interrupt()`), and durable operational auditability.
- **Zero-Cost Public Demo Readiness (Target):** Demonstrable end-to-end in interviews with `$0/month` and zero credit-card/UPI infrastructure constraints.

---

## 2. Current Architecture (As-Built Baseline)

### High-Level Component Flow
```text
data/raw/dynamic_supply_chain_logistics_dataset.csv (32,065 rows, 26 cols)
   │
   ▼  [scripts/ingest_legacy_data.py — Untested live, DB populated]
SQL Server 2022 (localhost:1433, database: master)
   ├── dbo.TBL_SC_FLEET_HIST_RAW (32,065 rows, 10 cols) ◄── DENY to USR_FDE_RO
   ├── FDE_VIEWS.VW_ACTIVE_FLEET (32,065 rows, 9 cols)  ◄── SELECT to USR_FDE_RO
   └── FDE_VIEWS.AgentAuditLog (0 rows)                 ◄── INSERT to USR_FDE_RO (UI-only writes)
          ▲                                                    ▲
          │ pyodbc / SQLAlchemy (direct T-SQL)                 │ Admin UI query (tab 2)
          │                                                    │
data/policy/Cold_Chain_Incident_SOP_v2.md                      │
   │                                                           │
   ▼  [scripts/ingest_sop_pinecone.py — Untested live, index populated]
Pinecone Serverless (fde-sop-index-local, 1024-dim, 4 vectors) │
          ▲                                                    │
          │ HuggingFace BAAI/bge-m3 (CPU)                      │
          │                                                    │
src/agent_tools.py (@tool functions)                           │
   ├── query_telemetry_db                                      │
   ├── fetch_corridor_conditions ──► api.open-meteo.com        │
   └── search_compliance_sop                                   │
          ▲                                                    │
          │ ToolNode                                           │
src/orchestrator.py (LangGraph ReAct: reasoner <-> tools, MemorySaver)
   ├── ChatNVIDIA (nvidia/nemotron-3.5-super-vl-120b-a12b) [Verified]
   └── ChatOllama (qwen2.5:7b) [Untested]
          ▲
          │
src/ui.py (Streamlit app: Dispatch Chat + Admin Audit Log tab)
```

### Technology Stack (Observed)
| Layer | Current Implementation | Location |
| :--- | :--- | :--- |
| Language & Package Manager | Python `3.14.2`, `uv` (`0.13.9`), `uv_build` | [pyproject.toml](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/pyproject.toml), [uv.lock](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/uv.lock) |
| Relational Database | Microsoft SQL Server 2022 (`16.0.4315.2`, Docker/WSL on port `1433`), `pyodbc==5.3.0`, `SQLAlchemy==2.0.52`, `ODBC Driver 18 for SQL Server` | [scripts/setup_security_and_view.sql](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/scripts/setup_security_and_view.sql) |
| Agent Framework | `langgraph==1.2.11`, `langchain-core==1.6.10`, `MemorySaver` | [src/orchestrator.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/orchestrator.py) |
| LLM Providers | `langchain-nvidia-ai-endpoints>=1.5.0` (`nvidia/nemotron-3.5-super-vl-120b-a12b`), `langchain-community` `ChatOllama` (`qwen2.5:7b`) | [src/orchestrator.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/orchestrator.py) |
| Vector Store & Embeddings | `pinecone==7.3.0`, `langchain-pinecone==0.2.13`, `langchain-huggingface==1.2.2` (`BAAI/bge-m3`), `langchain-openai==1.6.0` | [scripts/ingest_sop_pinecone.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/scripts/ingest_sop_pinecone.py), [src/agent_tools.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/agent_tools.py) |
| External Weather HTTP | `requests==2.34.2` calling Open-Meteo REST API | [src/agent_tools.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/agent_tools.py) |
| Frontend UI | `streamlit==1.62.0`, `pandas==3.0.5` | [src/ui.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/ui.py) |

---

## 3. Repository Structure

| Path | Responsibility & Entry Point Status | Notes |
| :--- | :--- | :--- |
| [src/ui.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/ui.py) | Primary Streamlit web entry point (`streamlit run src/ui.py`). Two views: Dispatch Console & Admin Security/Audit Logs. | Untested in browser; bare Python import succeeded. |
| [src/orchestrator.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/orchestrator.py) | Compiles `fde_agent` (`StateGraph`) and provides CLI chat loop (`__main__`). | Exports `fde_agent` for `src/ui.py`. |
| [src/agent_tools.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/agent_tools.py) | Defines `query_telemetry_db`, `fetch_corridor_conditions`, `search_compliance_sop`; includes `__main__` verification block. | Loads embeddings + Pinecone at module import time. |
| [src/prompts/system_prompt.txt](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/prompts/system_prompt.txt) | Business persona & markdown output template for the agent. | Loaded **only** in `orchestrator.py __main__`, **not** in `ui.py`. |
| [src/cold_chain_logistics/__init__.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/cold_chain_logistics/__init__.py) | Package entry point (`cold-chain-logistics` script in `pyproject.toml`). | Placeholder stub printing `"Hello from cold-chain-logistics!"`. |
| [scripts/ingest_legacy_data.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/scripts/ingest_legacy_data.py) | Batch-loads CSV subset into `dbo.TBL_SC_FLEET_HIST_RAW`. | Uses `if_exists='replace'`. |
| [scripts/setup_security_and_view.sql](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/scripts/setup_security_and_view.sql) | Creates `FDE_VIEWS` schema, `VW_ACTIVE_FLEET` view, `USR_FDE_RO` login/user, and permissions. | Missing `AgentAuditLog` DDL; contains hardcoded demo password. |
| [scripts/ingest_sop_pinecone.py](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/scripts/ingest_sop_pinecone.py) | Incremental MD5-cached ingestion of `.md/.txt/.pdf/.csv/.xlsx` SOP assets into Pinecone. | Untracked file (not yet committed to git). |
| [data/raw/dynamic_supply_chain_logistics_dataset.csv](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/data/raw/dynamic_supply_chain_logistics_dataset.csv) | Source telemetry CSV (`32,065` data rows, `26` columns, 0 nulls). | Timestamp range: `2021-01-01 00:00:00` to `2024-08-29 00:00:00`. |
| [data/policy/Cold_Chain_Incident_SOP_v2.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/data/policy/Cold_Chain_Incident_SOP_v2.md) | Active SOP policy document (`v2.4`, 17 lines). | Covers temp thresholds, LA/Long Beach port congestion, Tier 2 trigger. |
| [data/cache/ingestion_hash_cache.json](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/data/cache/ingestion_hash_cache.json) | Tracks MD5 hashes of ingested policy files. | Matches `Cold_Chain_Incident_SOP_v2.md` (`ff44f1e0a0a3c96d0fafc9a97976fa96`). |
| [data/source/data.txt](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/data/source/data.txt) | Records Kaggle dataset URL. | Reference metadata only. |
| [docs/instrutions.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/docs/instrutions.md) | Legacy manual setup notes (phases 0–6, EC2/systemd instructions, audit DDL). | Filename typo (`instrutions`); contains hardcoded credentials in git history. |
| [Misc/Materials/](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/Misc/Materials/Technical%20Design%20Document%20(TDD)_%20Cold-Chain%20Logistics%20AI-Assistant.pdf), [notes.pdf](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/notes.pdf) | Design TDD PDF, business presentation PDF, and handwritten architecture notes. | Reference artifacts; TDD mentions columns (`Shipment_ID`, `Cargo_Type`) that do not exist in SQL yet. |
| [.github/workflows/deploy.yml](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/.github/workflows/deploy.yml) | Manual `workflow_dispatch` SSH deployment to EC2 `systemd` service. | Obsolete under zero-cost non-EC2 constraint; untested. |
| [.streamlit/config.toml](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/.streamlit/config.toml) | Sets `fileWatcherType = "none"`. | Prevents PyTorch/Streamlit file-watcher crashes. |
| [pyproject.toml](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/pyproject.toml), [requirements.txt](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/requirements.txt) | Dependency definitions. | Out of sync (`langchain-nvidia-ai-endpoints` and Python version differ). |
| [README.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/README.md) | Repository README. | Currently **empty (0 bytes)**. |

> **Security note on untracked files:** `demo.pem` (RSA private key) and `.github/modernize/` (VS Code extension runtime hooks) exist locally as untracked files. Neither is ignored by `.gitignore`. Do not commit or print `demo.pem`.

---

## 4. Database (SQL Server & Telemetry Dataset)

### Verified Live State (`localhost:1433`, Database: `master`)
- **Engine:** `Microsoft SQL Server 2022 (RTM-CU27-GDR)` (`com.docker.backend` / `wslrelay` listening on `1433`; Docker CLI pipe was inaccessible from agent shell, so container flags were not directly inspected).
- **Driver:** `ODBC Driver 18 for SQL Server` (with `Encrypt=no;TrustServerCertificate=yes;`).

### Objects & Verified Row Counts
1. **`dbo.TBL_SC_FLEET_HIST_RAW`** (`32,065` rows, **no primary key, no indexes, no `Vehicle_ID` or `Shipment_ID`**):
   - Mapped from 9 of 26 CSV columns in `scripts/ingest_legacy_data.py`:
     - `TS_UTC` (`varchar(max)` ← `timestamp`)
     - `V_LAT` (`float` ← `vehicle_gps_latitude`)
     - `V_LON` (`float` ← `vehicle_gps_longitude`)
     - `IOT_TEMP_VAL_C` (`float` ← `iot_temperature`)
     - `CGO_COND_CD` (`float` ← `cargo_condition_status`)
     - `RISK_CLS_TXT` (`varchar(max)` ← `risk_classification`)
     - `DELAY_PROB_DEC` (`float` ← `delay_probability`)
     - `PRT_CNG_LVL` (`float` ← `port_congestion_level`)
     - `RT_RSK_IDX` (`float` ← `route_risk_level`)
     - `SYS_INGEST_FLAG` (`varchar(max)` ← constant `'Y'`)
   - **Unused CSV columns (17):** `fuel_consumption_rate`, `eta_variation_hours`, `traffic_congestion_level`, `warehouse_inventory_level`, `loading_unloading_time`, `handling_equipment_availability`, `order_fulfillment_status`, `weather_condition_severity`, `shipping_costs`, `supplier_reliability_score`, `lead_time_days`, `historical_demand`, `customs_clearance_time`, `driver_behavior_score`, `fatigue_monitoring_score`, `disruption_likelihood_score`, `delivery_time_deviation`.
   - **Dataset profile (verified):** 0 nulls; risk classes: `High Risk` (23,944), `Moderate Risk` (5,011), `Low Risk` (3,110); `iot_temperature` spans `-10.0°C` to `40.0°C` (`8,674` rows `> 4.0°C`); `100` rows fall in the Los Angeles box (`lat 33.0–34.5`, `lon -119.0 to -117.0`).

2. **`FDE_VIEWS.VW_ACTIVE_FLEET`** (`32,065` rows):
   - Semantic projection exposing `Timestamp`, `Latitude`, `Longitude`, `Current_Temperature_C` (`CAST(... AS FLOAT)`), `Cargo_Condition_Code`, `Risk_Classification`, `Delay_Probability`, `Port_Congestion_Level`, `Route_Risk_Index`.

3. **`FDE_VIEWS.AgentAuditLog`** (`0` rows):
   - Columns: `LogID` (`int`, PK identity), `Timestamp` (`datetime`, default `GETDATE()`), `SessionID` (`varchar(50)`), `NodeExecuted` (`varchar(50)`), `ToolName` (`varchar(100)`), `Content` (`nvarchar(max)`).
   - DDL currently lives in `docs/instrutions.md`, not in `scripts/setup_security_and_view.sql`.

### Permissions Model (Verified via `sys.database_permissions`)
- **`USR_FDE_RO` (Agent SQL Login/User):**
  - `GRANT SELECT` on `FDE_VIEWS.VW_ACTIVE_FLEET`
  - `GRANT INSERT` on `FDE_VIEWS.AgentAuditLog` (`SELECT` is **denied**)
  - `DENY SELECT` on `dbo.TBL_SC_FLEET_HIST_RAW`
  - `DENY ALTER, DELETE, INSERT, UPDATE` on `SCHEMA::dbo`
- **Admin User (`sa` locally):** Used by `ingest_legacy_data.py` and Tab 2 of `src/ui.py` to read `AgentAuditLog`.

---

## 5. Agent Implementation (Current Baseline)

### LangGraph Workflow (`src/orchestrator.py`)
- **State:** `AgentState` (`TypedDict` with `messages: Annotated[list[BaseMessage], add_messages]`).
- **Topology:** Two-node ReAct loop: `START -> reasoner -> (tools_condition) -> tools -> reasoner` or `END`.
- **Checkpointer:** In-memory `MemorySaver()` (lost on process restart).

### LLM Configuration
- Controlled by `os.getenv("Agent_llm", "NVIDIA").strip().upper()` (**warning:** case-sensitive mismatch with `AGENT_LLM` in `.env` on Linux):
  - `NVIDIA` (**Verified live**): `ChatNVIDIA(model="nvidia/nemotron-3.5-super-vl-120b-a12b", temperature=0)`.
  - `else` (**Untested**): `ChatOllama(model="qwen2.5:7b", temperature=0, num_predict=1024)`.

### Prompts & Tools
- **System prompt:** [src/prompts/system_prompt.txt](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/src/prompts/system_prompt.txt) enforces a 3-step sequence (`query_telemetry_db` → `fetch_corridor_conditions` → `search_compliance_sop`) and a 3-section markdown report (`Executive Summary`, `Telemetry & Environment Analysis`, `Required Action Plan`).
- **Registered Tools (`src/agent_tools.py`):**
  1. `query_telemetry_db(sql_query: str) -> str`: Runs raw T-SQL against SQL Server; checks only `sql_query.strip().upper().startswith("SELECT")` and caps output at `fetchmany(10)`.
  2. `fetch_corridor_conditions(latitude: float, longitude: float) -> str`: Calls Open-Meteo `current_weather=true` (timeout `6s`) and computes a synthetic `congestion_index = 8.5 if wind > 10.0 else 2.5`.
  3. `search_compliance_sop(query: str) -> str`: Queries Pinecone retriever (`k=2`), returning formatted text with `source_file` and `file_format`.

### Observed Limitations
- `src/ui.py` does **not** inject `system_prompt.txt` into graph state.
- `query_telemetry_db` fails out of the box because `.env` lacks `SQL_AGENT_USER`/`SQL_AGENT_PASSWORD`.
- When asked a procedural question (*Tier 1 vs Tier 2 escalation*), the agent bypassed `search_compliance_sop` and fabricated a Tier 1 definition (since `Cold_Chain_Incident_SOP_v2.md` only mentions `Tier 2 Logistics Manager` without defining Tier 1).
- No deterministic validation of SOP numeric thresholds, no HITL approval gate, no action execution, and no retry/timeout policy on LLM or DB calls.

---

## 6. RAG Implementation

### SOP Corpus & Chunking (`scripts/ingest_sop_pinecone.py`)
- **Source directory:** `data/policy/` (currently 1 file: [Cold_Chain_Incident_SOP_v2.md](file:///c:/Users/kaart/OneDrive/Documents/src/Agentic%20AI/src/agentic_ai/cold-chain-logistics/data/policy/Cold_Chain_Incident_SOP_v2.md), 3 sections covering fresh perishables `0.0°C–4.0°C` / critical breach `> 4.0°C`, Port of Long Beach/LA congestion `> 7.0`, and `High Risk` + `DELAY_PROB_DEC > 0.65` escalation).
- **Polymorphic parser:**
  - `.md`: `MarkdownHeaderTextSplitter` (`#`, `##`, `###`) → `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)`.
  - `.txt` / `.pdf`: `RecursiveCharacterTextSplitter` (PDF via `pypdf`, tracking `page_number`).
  - `.csv` / `.xlsx`: One `Document` per row (`"col: val | ..."`, tracking `row_index`).
- **Incremental caching:** Computes file-byte MD5 against `data/cache/ingestion_hash_cache.json`, purges deleted or modified files via `index_client.delete(filter={"source_file": {"$eq": file_name}})`, and upserts batches of `100` with IDs `{file_name}-chunk-{idx}`.

### Embeddings & Pinecone Vector Store
- **Mode selection:** `Embeddings_model` env var (`OPENAI` vs `LOCAL`, default `LOCAL`).
  - `LOCAL` (**Verified in Pinecone**): `HuggingFaceEmbeddings` with `BAAI/bge-m3` (`1024` dim, CPU) → index `fde-sop-index-local` (AWS `us-east-1`, cosine, **4 vectors live**).
  - `OPENAI` (**Untested**): `OpenAIEmbeddings` (`1536` dim) → index `fde-sop-index-openai`.
- **Important live finding:** Loading `BAAI/bge-m3` locally takes ~25–50s and ~2+ GB RAM at module import. Hosted NVIDIA NIM embedding endpoints (`baai/bge-m3`, `nvidia/nv-embedqa-e5-v5`, `nvidia/llama-3.2-nv-embedqa-1b-v2`, etc.) all returned `410 Gone` (end-of-life). **Pinecone Inference (`llama-text-embed-v2`, 1024-dim)** works live using the existing `PINECONE_API_KEY`.

---

## 7. External Integrations

| Service | Usage & Integration Details | Verified Status |
| :--- | :--- | :--- |
| **SQL Server 2022 (`pyodbc` / SQLAlchemy)** | Reads `FDE_VIEWS.VW_ACTIVE_FLEET` via `USR_FDE_RO`; `ui.py` writes `FDE_VIEWS.AgentAuditLog` via `USR_FDE_RO` and reads via admin credentials. | Verified live with `sa` and `USR_FDE_RO` (once agent credentials supplied). |
| **NVIDIA NIM API (`ChatNVIDIA`)** | Primary LLM (`nvidia/nemotron-3.5-super-vl-120b-a12b`) via `NVIDIA_API_KEY`. Free prototyping tier is rate-limited (~40 RPM). | LLM call verified live; NVIDIA hosted embedding models returned `410 Gone`. |
| **Pinecone Serverless** | Index `fde-sop-index-local` (`1024` dim, AWS `us-east-1`) via `PINECONE_API_KEY`. Starter free tier: 2 GB storage, 2M WUs/mo, 1M RUs/mo, 5M `llama-text-embed-v2` tokens/mo (10M promo through 2026-12-31). | Index query and Inference `llama-text-embed-v2` verified live. |
| **Open-Meteo API** | Keyless `GET https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true` (non-commercial CC-BY 4.0, 10k calls/day). | Verified live. |
| **Unused Keys in `.env`** | `GROQ_API_KEY`, `GOOGLE_API_KEY`, `TAVILY_API_KEY` exist in `.env` but are not referenced anywhere in `src/` or `scripts/`. | Present in `.env` only; unused. |

---

## 8. Frontend (`src/ui.py`)

- **How to run:** `uv run streamlit run src/ui.py` (browser interaction **untested** during audit; only Python module import was tested).
- **Implemented Features:**
  - **Sidebar:** Mode switcher (`Dispatch Console` / `Security & Audit Logs`), session token preview, LLM label (`Agent_llm` env var with misleading `'DEEPSEEK'` default fallback text), and `Purge Dispatch Workspace Session` reset button.
  - **Tab 1 — Dispatch Console:** Chat history (`st.session_state.ui_messages`), `st.status` streaming node progress, expandable tool call inputs/outputs, and silent `write_audit_log()` SQL inserts for `tool_input`, `tool_output`, and `reasoner_final`.
  - **Tab 2 — Security & Audit Logs:** Form comparing user input against `SQL_ADMIN_USER`/`SQL_ADMIN_PASSWORD` from `.env`, querying `FDE_VIEWS.AgentAuditLog ORDER BY Timestamp DESC` into `st.dataframe`.
- **Missing UI capabilities:** No fleet overview KPIs, no shipment/temperature anomaly dashboard, no HITL approval controls, no persistent audit view across page reruns (audit table vanishes on rerun because `if submit_admin:` is not stored in `session_state`).

---

## 9. Environment Setup

### Prerequisites
- Python `>= 3.14` (per `pyproject.toml`) and **`uv`** package manager (`0.13.9` installed).
- Microsoft **ODBC Driver 18 for SQL Server** (local Windows/Linux) or **ODBC Driver 17** (pre-installed on Streamlit Community Cloud).
- Running SQL Server 2022 instance (`localhost:1433` via Docker: `mcr.microsoft.com/mssql/server:2022-latest` with `>= 2 GB` RAM).
- Optional local Ollama (`qwen2.5:7b`) if running with non-NVIDIA `AGENT_LLM`.

### `uv` Setup Commands
```powershell
# Create/sync virtual environment from uv.lock
uv sync

# Run tool smoke checks (requires SQL_AGENT_USER & SQL_AGENT_PASSWORD in .env)
uv run python src/agent_tools.py

# Run CLI orchestrator
uv run python src/orchestrator.py

# Run Streamlit UI
uv run streamlit run src/ui.py

# Ingest data & SOPs (run in order on fresh DB/index)
uv run python scripts/ingest_legacy_data.py
# Execute scripts/setup_security_and_view.sql + AgentAuditLog DDL as admin
uv run python scripts/ingest_sop_pinecone.py
```

### Environment Variables Reference (`.env` — Never Commit Actual Values)
| Variable | Current `.env` Status | Expected Usage |
| :--- | :--- | :--- |
| `SQL_SERVER_HOST` | Commented out (`localhost` default) | SQL Server hostname or IP |
| `SQL_SERVER_PORT` | Set (`1433`) | SQL Server TCP port |
| `SQL_ADMIN_USER` | Set (`sa`) | Admin user for ingestion & Audit tab |
| `SQL_ADMIN_PASSWORD` | Set | Admin SQL password |
| `SQL_AGENT_USER` | **Missing** (code defaults `"USR_FDE_RO"`) | Restricted agent SQL user |
| `SQL_AGENT_PASSWORD` | **Missing (causes Tool 1 login error)** | Password for `USR_FDE_RO` |
| `PINECONE_API_KEY` | Set | Pinecone API authentication |
| `AGENT_LLM` | Set (`NVIDIA`) | **Bug:** code reads `Agent_llm` (breaks on Linux) |
| `NVIDIA_API_KEY` | Set | NVIDIA NIM `ChatNVIDIA` endpoint |
| `Embeddings_model` | Set (`LOCAL`) | `LOCAL` (`BAAI/bge-m3`) or `OPENAI` |
| `Local_Embedding_Model` | Set (`BAAI/bge-m3`) | HuggingFace model ID |
| `GROQ_API_KEY`, `GOOGLE_API_KEY`, `TAVILY_API_KEY` | Set (unused) | Reserved / currently unreferenced |

> **Warning:** Current `.env` also contains an accidental stray `"` line (`"=None` when parsed). Clean this up during Phase 2.

---

## 10. Verified Issues & Untested Assumptions

### Verified Issues (Confirmed by Code Inspection or Live Probe)
1. **Missing `SQL_AGENT_PASSWORD` in `.env`:** `src/agent_tools.py` fails immediately with SQL Server error `18456` (`PWD=None`).
2. **Linux Case-Sensitivity Bug:** `.env` defines `AGENT_LLM`, while `orchestrator.py` and `ui.py` read `Agent_llm`. Succeeds on Windows only; silently switches to `ChatOllama` on Linux/Docker.
3. **System Prompt Not Loaded in UI:** `src/ui.py` never passes `src/prompts/system_prompt.txt` into `fde_agent`.
4. **Weak SQL Guardrail & Resource Leaks:** `query_telemetry_db` only checks `startswith("SELECT")` (allows `;` stacked queries, blocks `WITH` CTEs, truncates at 10 rows without notice, creates un-disposed SQLAlchemy `Engine` per call). Same engine-leak pattern in `ui.py` admin query.
5. **Streamlit Ordering & Import-Time Blocking:** `ui.py` imports `fde_agent` (loading `BAAI/bge-m3` and `@st.cache_resource`) *before* `st.set_page_config()`.
6. **Hallucination / Grounding Gaps:** Agent fabricated Tier 1 escalation rules without calling `search_compliance_sop`; `fetch_corridor_conditions` synthesizes `congestion_index` solely from wind speed while labeling it live corridor telemetry.
7. **Missing Entity Keys & Schema Drift:** Dataset/table lacks `Shipment_ID`/`Vehicle_ID`, PKs, and indexes; `if_exists='replace'` wipes schema customizations; `AgentAuditLog` DDL is missing from `setup_security_and_view.sql`.
8. **Security & Hygiene Risks:** `demo.pem` is untracked in repo root; `.gitignore` omits `*.pem` and `.streamlit/secrets.toml`; hardcoded passwords exist in `scripts/setup_security_and_view.sql` and `docs/instrutions.md`.
9. **Package/Config Drift:** `pyproject.toml` vs `requirements.txt` mismatch (`langchain-nvidia-ai-endpoints` missing from `requirements.txt`, Python `3.12` comment vs `>=3.14`); `README.md` is empty; zero automated tests exist.
10. **NVIDIA Embeddings EOL:** Verified all tested NVIDIA hosted embedding models return `410 Gone`; Pinecone Inference (`llama-text-embed-v2`) works live.

### Untested / Unverified Items
- `ChatOllama` (`qwen2.5:7b`) local fallback execution.
- `OPENAI` embedding branch (`fde-sop-index-openai`).
- Live browser rendering and multi-turn UI interactions in `streamlit run src/ui.py`.
- End-to-end execution of `scripts/ingest_legacy_data.py` and `scripts/ingest_sop_pinecone.py` (not run during audit to avoid mutating live data).
- `.github/workflows/deploy.yml` (obsolete EC2 workflow).
- Actual provisioning/connection to MonsterASP.NET Free SQL Server and Streamlit Community Cloud.

---

## 11. Target Architecture & Phased Roadmap

### Proposed Three MCP Servers (Not Yet Implemented)
Keep database/API details encapsulated inside 3 cohesive MCP servers (default `stdio` transport, optional `streamable-http` for split hosting):
1. **`fleet-data` MCP Server (`src/mcp_servers/fleet_server.py`):** Parameterized, read-only SQL operations over `FDE_VIEWS.VW_ACTIVE_FLEET` (geospatial search, at-risk shipments, temperature trends, summary metrics, plus tightly AST/regex-validated read-only fallback). Never exposes raw `dbo` tables or write queries.
2. **`corridor-knowledge` MCP Server (`src/mcp_servers/corridor_knowledge_server.py`):** Live weather (Open-Meteo) with explicit separation of observed weather vs. derived risk advisories, plus Pinecone SOP search with source attribution and similarity thresholds.
3. **`operations` MCP Server (`src/mcp_servers/operations_server.py`):** Scoped operational writes (`create_operational_alert`, `record_intervention_decision`, `execute_approved_intervention`, `get_audit_history`) backed by dedicated `FDE_VIEWS` audit/intervention tables.

### Proposed Structured LangGraph Workflow (Not Yet Implemented)
```text
START ─► router_node (intent classification: incident / analytics / sop_qa / chat)
            ├──► sop_qa / chat ──► corridor-knowledge MCP (if SOP) ──► final_response ─► END
            └──► incident / analytics
                    │
                    ▼
             investigate_node (bounded MCP tool calls: fleet-data + corridor-knowledge)
                    │
                    ▼
             risk_assessment_node (deterministic Python SOP threshold checks + Pydantic RiskAssessment)
                    │
                    ├── (No consequential action) ──► execute_and_audit_node ─► END
                    └── (Consequential action required)
                            │
                            ▼
                     approval_gate_node (LangGraph interrupt() ─► UI Approve/Reject/Modify)
                            │
                            ▼
                     execute_and_audit_node (operations MCP + persistent SQL audit) ─► END
```

### Roadmap Status (Phases 1–5 Implemented)
- **Phase 1 (Complete):** Repository audit, live runtime/DB/Pinecone/hosting verification, and `docs/PROJECT_CONTEXT.md`.
- **Phase 2 — Core Engineering (Complete):**
  - Updated `.gitignore` (`*.pem`, `.streamlit/secrets.toml`, `.github/modernize/`), added `.env.example`, removed hardcoded passwords and `demo.pem`.
  - Centralized config via `src/config.py` (`pydantic-settings` + Streamlit `st.secrets`), `src/db.py` connection pooling + ODBC 17/18 auto-detection, `src/sql_guard.py` strict read-only guardrails, `src/embeddings.py` lazy factory + `PINECONE_INFERENCE` support, `src/risk_rules.py` deterministic SOP validation, and idempotent `scripts/setup_security_and_view.sql` / `scripts/init_db.py` with synthetic `SYN-SHP-*` / `SYN-VEH-*` IDs.
  - Added offline `unittest` suite in `tests/` (Phase 2 baseline tests passed 31/31 prior to Phase 3–5 additions).
- **Phase 3 — Agentic Architecture (Complete; tests deferred per user request):**
  - Installed `mcp==2.4.0` (`pyproject.toml` / `uv.lock`).
  - Implemented service layer (`src/services/fleet_service.py`, `corridor_service.py`, `operations_service.py`), 3 `stdio` MCP servers (`src/mcp_servers/fleet_server.py`, `corridor_knowledge_server.py`, `operations_server.py`), `src/mcp_client.py` dynamic `tools/list` bridge, `FDE_VIEWS.OperationalInterventions` DDL, and structured LangGraph workflow with `interrupt()` HITL in `src/orchestrator.py`.
- **Phase 4 — Product Refinement (Complete; tests deferred per user request):**
  - Upgraded `src/ui.py` into a 3-mode Streamlit Control Tower (`Fleet Overview`, `Dispatch Copilot` with interactive HITL approval, `Operations & Audit`), added `explain_shipment_risk()` (`0–100`), separated `prepare_alerts` before `approval_gate`, enhanced SOP corpus & SHA-256 chunk deduplication + lexical boost in `scripts/ingest_sop_pinecone.py` and `src/services/corridor_service.py`.
- **Phase 5 — Production Deployment (Complete):**
  - Added `src/health.py` diagnostics, `st.secrets` support in `src/config.py`, `fast_executemany` + `chunksize=1000` in `scripts/ingest_legacy_data.py`, cloud-shared DB DDL (`scripts/setup_cloud_db.sql` + `scripts/init_db.py --mode cloud`), `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements-cloud.txt`, `.streamlit/secrets.toml.example`, `.github/workflows/ci.yml`, `README.md`, and `docs/DEPLOYMENT.md`.

---

## 12. Deployment Constraints & Hosting Analysis

### Strict User Constraints
- **$0/month total cost**, **no credit card**, **no UPI**, **no paid trials** that convert to billing.
- Publicly accessible URL (full deployed stack, not UI-only pointing at a laptop).
- Retain **SQL Server** (do not blindly migrate to PostgreSQL/MongoDB).

### Verified Platform Findings
| Platform | CC Required? | Verified Specs / Limits | Verdict for Cloud-Chain |
| :--- | :--- | :--- | :--- |
| **Streamlit Community Cloud** | **No** | `690 MB–2.7 GB` RAM; sleeps after **12h inactivity** (manual wake click); **Microsoft ODBC Driver 17 pre-installed** (`pyodbc` works without `packages.txt`). | **Best free host** for Streamlit UI + LangGraph + `stdio` MCP (must use cloud embeddings, not local `BAAI/bge-m3`, to avoid OOM). |
| **MonsterASP.NET Free Tier** | **No** | **1× MS SQL Server DB (1 GB cap)** with **remote external ODBC/SSMS access** enabled via control panel; archives after **6 months** zero activity; shared SQL instance (target DB scripts only, no `sa` server-level `CREATE LOGIN`). | **Best viable zero-CC SQL Server host** (32k rows + audit tables fit easily inside 1 GB). |
| **Render Free Web Service** | **No** | **512 MB RAM**, Docker supported (`msodbcsql18`), 750 hrs/mo, no persistent disk, spins down after **15 min** (~60s cold start). | Viable optional host for lightweight HTTP MCP/backend; **cannot** run SQL Server (`>= 2 GB` RAM required). |
| **Railway Free Plan** | **No** | `0.5 GB` RAM, `0.5 GB` volume, sleeps after 5–10 min inactivity. | **Cannot** run SQL Server (`>= 2 GB` RAM required). |
| **Pinecone Starter** | **No** | `2 GB` storage, `5M` `llama-text-embed-v2` tokens/mo (`10M` promo through Dec 31, 2026). | **Fits cleanly** for both vectors and serverless embeddings. |
| **Somee.com Free** | **No** | Only **30 MB** MS SQL DB; requires 5 web visits/month. | Too tight if audit/operational logs grow. |
| **Hugging Face Spaces (Docker)** | N/A | **Blocked on free tier:** Docker & CPU compute Spaces require **HF PRO ($9/mo)**; free accounts limited to Static or ZeroGPU Gradio. | **Unsuitable** without paying. |
| **AWS / Azure / GCP / Fly.io / Koyeb** | **Yes** | Credit card (or $29 auth hold on Koyeb) required at signup/free-tier activation. | **Disqualified** by strict no-CC rule. |

> **Honest Trade-Off Note:** Self-hosting the `mssql/server:2022-latest` Docker container in the cloud is impossible under `$0 + no-CC` constraints because SQL Server requires `>= 2 GB` RAM and persistent storage. **Streamlit Community Cloud + MonsterASP.NET Free SQL Server + Pinecone Starter + NVIDIA NIM** provides the best genuinely free, end-to-end public deployment; MonsterASP.NET's shared-DB user model will require adapting SQL setup scripts to support target-DB permissions alongside local Docker `sa` setup.

---

## 13. Development Rules for Future Agents

1. **Preserve Existing Stack:** Use Python (`uv`), LangGraph, SQL Server (`pyodbc`/SQLAlchemy), Pinecone, Streamlit, Docker (local), and GitHub Actions. **Do NOT introduce** PostgreSQL, Redis, Jest, Kubernetes, or paid cloud infrastructure.
2. **New Dependency Gate:** Before adding any external package outside `pyproject.toml`, document what it does, why the existing stack cannot do it, the problem solved, operational/learning cost, billing impact (`$0`), and interview relevance—and obtain user approval. (Exception: Python stdlib `unittest` needs no dependency; `mcp` / `langchain-mcp-adapters` was proposed in Phase 1 awaiting user confirmation.)
3. **Database Security Boundaries:** Never expose `dbo.TBL_SC_FLEET_HIST_RAW` or unrestricted DDL/DML to the agent. Keep telemetry reads scoped to `FDE_VIEWS.VW_ACTIVE_FLEET` and isolate operational writes to dedicated `FDE_VIEWS` audit/intervention tables.
4. **Secrets Hygiene:** Never hardcode credentials in Python, SQL, or Markdown; never commit `.env`, `*.pem`, or `.streamlit/secrets.toml`; never log API keys or connection passwords.
5. **Incremental Execution & Verification:** Follow Phases 2 → 5 sequentially without rewriting working components unnecessarily. Always verify changes with offline `unittest` (using mocks for DB/LLM/Pinecone/HTTP—never paid API calls in tests) and report only directly observed results.
6. **Git Discipline:** Do not commit or push changes unless explicitly authorized by the user.
