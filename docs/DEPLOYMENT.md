# Cloud-Chain Deployment Guide (Zero-Cost Public Hosting & Local Docker)

> **Constraint Policy:** `$0/month` total cost, **no credit card**, **no UPI**, and **no paid trials** that auto-convert to billing, while keeping **Microsoft SQL Server**, **Pinecone**, **LangGraph**, **MCP (`stdio`)**, and **Streamlit**.

---

## 1. Deployment Architecture Overview

### A. Verified Zero-Cost Public Architecture (Recommended for Interviews)
```text
Public Browser User
        │ HTTPS
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Streamlit Community Cloud (Free Tier — $0, No Credit Card)                 │
│  • src/ui.py (Streamlit Dashboard + HITL Approval Queue)                  │
│  • src/orchestrator.py (LangGraph Stateful Workflow)                      │
│  • src/mcp_client.py ──(stdio JSON-RPC)──► 3 Isolated MCP Server Processes│
│      ├── fleet-data         (src/mcp_servers/fleet_server.py)             │
│      ├── corridor-knowledge (src/mcp_servers/corridor_knowledge_server.py)│
│      └── operations         (src/mcp_servers/operations_server.py)        │
│  • Pre-installed Microsoft ODBC Driver 17 for SQL Server                  │
└───────┬──────────────────────────┬───────────────────────────┬────────────┘
        │ ODBC / TLS (1433)        │ HTTPS                     │ HTTPS
        ▼                          ▼                           ▼
┌────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
│ MonsterASP.NET     │   │ Pinecone Starter     │   │ NVIDIA NIM / Open-   │
│ Free MS SQL Server │   │ • 2 GB Vector Index  │   │ Meteo REST APIs      │
│ • 1 GB DB cap      │   │ • llama-text-embed-  │   │ • Nemotron LLM       │
│ • Remote ODBC ON   │   │   v2 Inference API   │   │ • Open-Meteo Weather │
│ • 32k fleet rows   │   │   (5M tokens/mo free)│   │   (CC-BY 4.0 keyless)│
│ • Audit & HITL tbls│   └──────────────────────┘   └──────────────────────┘
└────────────────────┘
```

### B. Full Local Container Parity (`docker-compose.yml`)
For local development and deterministic demos, `docker-compose.yml` runs two containers:
- `mssql`: `mcr.microsoft.com/mssql/server:2022-latest` (`Express`, `2.5 GB` container memory cap, persistent `mssql_data` volume, `sqlcmd` health check).
- `app`: Built from `Dockerfile` (`python:3.12-slim` + `msodbcsql18` + non-root `appuser` + `/_stcore/health` check).

---

## 2. Hosting Platform Comparison & Verified Free-Tier Limits

| Component / Platform | Credit Card Required? | Verified Free-Tier Resources & Limits | Sleep / Persistence Behavior | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Streamlit Community Cloud** (UI + LangGraph + `stdio` MCP) | **No** | **690 MB – 2.7 GB RAM**, 0.078–2 vCPU, 50 GB repo env; pre-installs **ODBC Driver 17 for SQL Server** (`pyodbc` works without `packages.txt`). Unlimited public apps. | Sleeps after **12h** of zero visitor traffic; visitor clicks *"Yes, get this app back up!"* to wake. Ephemeral local disk. | **Selected** for App + MCP host (requires `PINECONE_INFERENCE` embeddings to avoid loading `torch` + `BAAI/bge-m3` RAM). |
| **MonsterASP.NET Free** (Microsoft SQL Server) | **No** | **1× MS SQL Server DB (1 GB cap)**; remote external SSMS/ODBC access supported once enabled in control panel; shared SQL host (no server-wide `sa` `CREATE LOGIN`). | Archives database after **6 months** of zero web/DB traffic (recoverable via support ticket). | **Selected** for free remote SQL Server (`32,065` fleet rows + view + audit tables fit cleanly under 1 GB). |
| **Pinecone Starter + Inference** (Vector DB + Embeddings) | **No** | **2 GB** index storage, **2M WUs/mo**, **1M RUs/mo**, up to 5 serverless indexes; **5M `llama-text-embed-v2` tokens/mo** free (10M promo through Dec 31, 2026). | Always-on managed serverless API; persistent vectors. | **Selected** for SOP RAG vectors & serverless embeddings. |
| **Render Free Web Service** (Optional container fallback) | **No** | **512 MB RAM**, Docker supported (`msodbcsql18`), 750 free instance hrs/mo. | Spins down after **15 min** inactivity (~1 min cold start); **no persistent disk**. | Viable for lightweight Dockerized app/HTTP MCP; **cannot** run SQL Server (`>= 2 GB` RAM required). |
| **Railway Free Plan** | **No** | `0.5 GB` RAM, `0.5 GB` volume, small monthly credit after 30-day trial. | Sleeps after 5–10 min outbound inactivity. | **Cannot** run SQL Server (`>= 2 GB` RAM required). |
| **Somee.com Free** (MS SQL) | **No** | **30 MB** MS SQL cap; requires >= 5 visits/month. | Deletes/suspends if inactive. | Too small for 32k fleet records + growing audit tables. |
| **Hugging Face Spaces (Docker)** | N/A | CPU Basic (`16 GB` RAM) has $0 hourly charge, **but Docker & CPU compute Spaces require HF PRO ($9/mo)**; free accounts limited to Static HTML or ZeroGPU Gradio. | Sleeps after 48h; ephemeral disk. | **Disqualified** under `$0` strict rule. |
| **AWS / Azure / GCP / Fly.io / Koyeb** | **Yes** | All require a credit card (or $29 auth hold on Koyeb) at account/free-tier setup. | N/A | **Disqualified** by strict no-credit-card rule. |

### Honest Assessment on Self-Hosting SQL Server in the Cloud
Microsoft SQL Server 2022 Linux containers require at least **2 GB RAM** plus persistent storage (`/var/opt/mssql`). **No zero-cost, no-credit-card container PaaS offers >= 2 GB RAM + persistent volumes.** Therefore:
- Self-hosting the `mssql/server:2022-latest` container in the cloud is **not possible** for `$0` without a card.
- Using **MonsterASP.NET Free SQL Server** (1 GB managed MS SQL) preserves **real Microsoft SQL Server (`T-SQL`, views, RBAC, `pyodbc`)** at `$0` with zero card onboarding. The trade-off is that MonsterASP.NET uses a shared SQL server instance where you do not hold `sa` privileges (`CREATE LOGIN` is done via the control panel rather than T-SQL), which is why `scripts/setup_cloud_db.sql` and `scripts/init_db.py --mode cloud` are provided.

---

## 3. Required Environment Variables & Secrets Management

Never commit `.env`, `*.pem`, or `.streamlit/secrets.toml` to git. Use:
- **Local / Docker:** Copy `.env.example` to `.env`.
- **Streamlit Community Cloud:** Paste `.streamlit/secrets.toml.example` (filled with real values) into **App Settings → Secrets**. `src/config.py` automatically loads top-level `st.secrets` entries into the environment at runtime.

| Variable | Local Docker Value | Zero-Cost Cloud Value (Streamlit Cloud + MonsterASP) |
| :--- | :--- | :--- |
| `SQL_SERVER_HOST` | `localhost` (or `mssql` in Compose) | `dbXXXX.public.databaseasp.net` |
| `SQL_SERVER_PORT` | `1433` | `1433` |
| `SQL_SERVER_DATABASE` | `master` | Your MonsterASP database name (e.g., `db12345`) |
| `SQL_ODBC_DRIVER` | `ODBC Driver 18 for SQL Server` | Leave blank `""` (auto-detects `ODBC Driver 17` on Streamlit Cloud) |
| `SQL_ENCRYPT` | `no` | `yes` |
| `SQL_TRUST_SERVER_CERT` | `yes` | `yes` |
| `SQL_ADMIN_USER` / `SQL_ADMIN_PASSWORD` | `sa` / `<password>` | Main MonsterASP DB user / password |
| `SQL_AGENT_USER` / `SQL_AGENT_PASSWORD` | `USR_FDE_RO` / `<password>` | Secondary restricted DB user / password |
| `PINECONE_API_KEY` | `<key>` | `<key>` |
| `AGENT_LLM` / `NVIDIA_API_KEY` | `NVIDIA` / `<key>` | `NVIDIA` / `<key>` |
| `EMBEDDINGS_MODEL` | `LOCAL` or `PINECONE_INFERENCE` | **`PINECONE_INFERENCE`** *(mandatory on free cloud RAM)* |
| `PINECONE_INFERENCE_MODEL` | `llama-text-embed-v2` | `llama-text-embed-v2` |
| `PINECONE_INDEX_INFERENCE` | `fde-sop-index-inference` | `fde-sop-index-inference` |

---

## 4. Database Initialization & Migration Steps

### Option A: Local Docker (`docker-compose.yml` or existing local container)
```powershell
# 1. Start local SQL Server + App containers (or start local SQL Server only)
docker compose up -d mssql

# 2. Load 32,065 legacy fleet rows with fast_executemany batching
uv run python scripts/ingest_legacy_data.py

# 3. Apply idempotent semantic view, synthetic IDs, audit tables, and USR_FDE_RO RBAC
uv run python scripts/init_db.py --mode local

# 4. Index cold-chain SOP documents into Pinecone
uv run python scripts/ingest_sop_pinecone.py
```

### Option B: Zero-Cost Cloud (MonsterASP.NET + Streamlit Community Cloud)
1. **Provision MS SQL Database on MonsterASP.NET:**
   - Create a free MS SQL database (`1 GB`).
   - Under **Databases → Users**, enable **Remote Access** on your main admin user and copy the public host (`dbXXXX.public.databaseasp.net`) and database name.
   - Create a secondary DB user for the AI agent (e.g. `USR_FDE_RO`) with **Remote Access** enabled (or minimal connection-string access).
2. **Load Data & Apply Cloud RBAC DDL from your local terminal:**
   - Set `SQL_SERVER_HOST`, `SQL_SERVER_DATABASE`, `SQL_ENCRYPT=yes`, `SQL_ADMIN_*`, and `SQL_AGENT_*` temporarily in `.env` (or environment variables), plus `EMBEDDINGS_MODEL=PINECONE_INFERENCE`.
   ```powershell
   # Bulk load 32,065 rows to remote MonsterASP SQL Server
   uv run python scripts/ingest_legacy_data.py

   # Create FDE_VIEWS.VW_ACTIVE_FLEET, AgentAuditLog, OperationalInterventions, and agent RBAC
   uv run python scripts/init_db.py --mode cloud

   # Index SOPs using serverless Pinecone Inference (llama-text-embed-v2, 1024-dim)
   uv run python scripts/ingest_sop_pinecone.py

   # Verify end-to-end connectivity & health before publishing UI
   uv run python -m src.health
   ```
3. **Prepare Streamlit Community Cloud Deployment:**
   - Note on `requirements.txt`: Streamlit Community Cloud installs `requirements.txt` automatically and has Python `3.12` by default. Because `requirements.txt` retains `torch` / `sentence-transformers` / `faiss-cpu` for local `BAAI/bge-m3` runs, either deploy from a branch where `requirements.txt` matches `requirements-cloud.txt`, or replace `requirements.txt` with `requirements-cloud.txt` if deploying strictly with `PINECONE_INFERENCE`.
   - Connect the GitHub repository in `share.streamlit.io`, set **Main file path** to `src/ui.py`, select **Python 3.12** under Advanced Settings, and paste your secrets from `.streamlit/secrets.toml.example`.

---

## 5. Persistent Storage Strategy & Sleep/Restart Behavior

| State Category | Storage Layer | Survives App Container Sleep / Restart? |
| :--- | :--- | :--- |
| Fleet Telemetry (`32,065` rows) | SQL Server (`dbo.TBL_SC_FLEET_HIST_RAW` via `VW_ACTIVE_FLEET`) | **Yes** (Docker volume `mssql_data` locally / MonsterASP DB in cloud) |
| Operational Alerts & HITL Decisions | SQL Server (`FDE_VIEWS.OperationalInterventions`) | **Yes** (durable across UI/container restarts) |
| Execution & Tool Audit Logs | SQL Server (`FDE_VIEWS.AgentAuditLog`) | **Yes** (append-only SQL table) |
| SOP Compliance Embeddings | Pinecone Serverless (`fde-sop-index-local` / `fde-sop-index-inference`) | **Yes** (managed vector DB) |
| Active Chat Thread Checkpoints | LangGraph `MemorySaver` | **No** (in-memory per running session; historical decisions remain durable in SQL Server) |

---

## 6. Health Checks & CI/CD

- **Application Health CLI:**
  - Full check (config + ODBC driver + SQL Server view count + Pinecone index stats):
    `uv run python -m src.health`
  - Offline / CI config + MCP registry check:
    `uv run python -m src.health --config-only`
  - Live MCP `stdio` server spawn & tool discovery probe:
    `uv run python -m src.health --probe-mcp`
- **Container / Streamlit HTTP Health Endpoint:** `GET /_stcore/health` returns `200 ok` (configured in `Dockerfile` `HEALTHCHECK`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Automatically runs on every push/PR to `main` using `uv` (`py_compile`, offline `unittest` suite, and MCP/config structure validation).
- **Legacy EC2 Workflow (`.github/workflows/deploy.yml`):** Preserved for reference only; superseded by the zero-cost deployment architecture above.
