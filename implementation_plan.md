# AgentLens AI — SaaS Product Redesign Implementation Plan

## 1. Inspection Summary
- Existing SQLite DB (`data/agentlens.db`) contains preserved records: 3 agents, 85 traces, 252 spans, 1 dataset (26 cases across 5 categories), 2 eval runs (260 eval results), 3 prompt versions, 2 model configs, and 2 alerts.
- Verified dependencies in `.venv`: `streamlit 1.68.0`, `plotly 7.2.0`, `pandas 3.1.2`, `openai 3.66.0`, `langfuse 5.3.0`, `deepeval 4.3.7`, `fastapi 0.165.2`, `uvicorn`, `httpx`, `python-dotenv`, `pytest`.
- Verified live integrations: NVIDIA Build API (`nvidia/nemotron-3.5-super-vl-120b-a12b`) and Langfuse Cloud (`https://cloud.langfuse.com`).

## 2. Phased Redesign Architecture
1. **Multi-User Auth & Workspace Isolation (`src/auth/`, `src/db/`):**
   - Add `users`, `workspaces`, `user_sessions`, `password_reset_tokens`, and `reports` tables.
   - Non-destructively migrate `workspace_id` onto existing domain tables (`ws_demo` default so zero existing data is lost).
   - `hashlib.scrypt` salted password hashing, session expiration, password reset flow, and strict workspace query scoping.
2. **Design System & Original SVG Assets (`src/ui/styles.py`, `src/ui/assets.py`, `.streamlit/config.toml`):**
   - Matte Black (`#080B12`), Deep Navy (`#0D1424`), Secondary Navy (`#121C30`), Electric Blue (`#3B82F6`), Success (`#22C55E`), Warning (`#F59E0B`), Error (`#EF4444`).
   - 8 bespoke vector SVG assets (Hero, Dashboard Preview, Evaluation, Observability, Agent Connection, Onboarding, Integrations, and Empty States).
3. **Public Landing Page, Auth & Guided Onboarding:**
   - Responsive SaaS landing page (`Home`, `Features`, `How It Works`, `Integrations`, `Documentation`, `Sign In`, `Get Started Free`, `Try Demo Without Signing Up`).
   - 3-step onboarding wizard (Connect Provider → Connect/Create Agent → Run First Evaluation & Inspect Trace).
4. **7-Section SaaS Navigation & Modules:**
   - **Dashboard**, **My Agents** (Built-in Profiles + Agent Details + Agent Playground + External Agent Integrations), **Evaluations** (all 10 metrics + 26-case benchmark), **Activity & Traces** (Pending/Delivered/Failed Langfuse status), **Experiments**, **Reports** (8 report types in CSV/Markdown/JSON), and **Settings**.
5. **Verification:**
   - Expanded `pytest` suite covering auth, password hashing, workspace isolation, 10 evaluation metrics, reports, external agents, NVIDIA, Langfuse, and UI navigation, plus live server verification.
