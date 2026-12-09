# AgentLens AI — Build Better AI Agents. Trust Every Response.

**AgentLens AI** is an AI Agent Evaluation, Monitoring, Observability and Optimization SaaS Platform built with **Python**, **Streamlit**, **Plotly**, **Pandas**, **Supabase PostgreSQL (`psycopg` v3)**, **DeepEval**, **Langfuse v5**, **FastAPI**, and **NVIDIA Build API** (`nvidia/nemotron-3.5-super-vl-120b-a12b`).

## User Journey & SaaS Modules
1. **Public Landing Page:** Overview, features, 4-step workflow, integrations, use cases, FAQ, Sign In, Get Started Free, and **Explore Live Demo**.
2. **Authentication & Workspaces:** Salted `scrypt` password hashing, expiring server-side sessions, password reset flow, and isolated per-user workspaces (`Try Demo Without Signing Up` opens the isolated Demo Workspace).
3. **Guided Onboarding:** 3-step setup (Connect Provider → Connect/Create Agent → Run First Evaluation & Inspect Trace).
4. **7-Section Workspace Navigation:**
   - **Dashboard:** 6 executive KPIs, date/agent/status filters, quick actions, analytics charts, recent activity, and integration status.
   - **My Agents:** Built-in NVIDIA profiles, Agent Details, live **Agent Playground**, and **External Integrations** (Python SDK + HTTP API).
   - **Evaluations:** Guided evaluation across **10 metrics** (Correctness, Relevance, Faithfulness, Hallucination Safety, Context Precision, Context Recall, Citation Validation, Instruction Following, Safety, Latency SLA) + **26-case 5-category benchmark**.
   - **Activity & Traces:** Searchable trace explorer, nested span waterfalls, and explicit **Pending / Delivered / Failed** Langfuse Cloud trace verification.
   - **Experiments:** Prompt versioning, independent A/B & model runs, side-by-side output diff, and regression detection.
   - **Reports:** 8 downloadable report types in CSV, Markdown, and JSON.
   - **Settings:** NVIDIA AI, Langfuse, DeepEval, Runtime Mode (Demo/Live), Account, Workspaces, and Data Retention.

## Windows Setup & Run Commands

```powershell
cd "c:\Agent Evaluation & Observability Dashboard"

# 1. Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configure optional Live Mode credentials in .env (never commit .env)
copy .env.example .env

# 3. Run automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# 4. Launch AgentLens AI (or run .\run.bat)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Streamlit Community Cloud & Supabase PostgreSQL Deployment

- **Repository Entry Point:** `app.py` (run from repository root)
- **Permanent Database:** Supabase PostgreSQL via `DATABASE_URL` (`psycopg` v3 with SSL enforced automatically). User accounts, hashed `scrypt` passwords, expiring server-side sessions, workspaces, agents, traces, evaluations, and reports persist permanently across Streamlit restarts and redeployments.
- **Demo Mode Without LLM/Langfuse Keys:** Works out of the box with no NVIDIA/Langfuse keys configured (`Try Demo Without Signing Up`).
- **Secrets Configuration (App Settings → Secrets):**

```toml
DATABASE_URL = "postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require"
NVIDIA_API_KEY = "your_nvidia_api_key"
LANGFUSE_SECRET_KEY = "your_langfuse_secret_key"
LANGFUSE_PUBLIC_KEY = "your_langfuse_public_key"
LANGFUSE_HOST = "https://cloud.langfuse.com"
```

### Known Community Cloud Limitations
1. **External FastAPI Ingestion (`127.0.0.1:8502`):** The background FastAPI ingestion server binds to loopback `127.0.0.1:8502` for local/self-hosted use and is not publicly reachable from external agents when running inside Streamlit Community Cloud.
2. **Legacy Local SQLite Accounts:** Any user accounts previously registered on an ephemeral SQLite filesystem in Community Cloud before connecting Supabase PostgreSQL will need to be signed up once in PostgreSQL (or migrated from a local backup via `scripts/migrate_sqlite_to_postgres.py`).
