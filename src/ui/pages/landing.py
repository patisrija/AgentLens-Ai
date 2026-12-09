"""Public SaaS landing page for AgentLens AI with responsive section navigation."""

from __future__ import annotations

import streamlit as st

from src.ui.assets import (
    agent_connect_svg,
    brand_logo_svg,
    dashboard_preview_svg,
    eval_illustration_svg,
    hero_monitoring_svg,
    integration_emblem_svg,
    observability_svg,
    onboarding_svg,
)


def _go(view: str, auth_tab: str = "signin") -> None:
    st.session_state["public_view"] = view
    st.session_state["auth_tab"] = auth_tab
    st.rerun()


def _set_section(section_name: str) -> None:
    st.session_state["landing_section"] = section_name


def _toggle_landing_theme() -> None:
    cur = st.session_state.get("theme_mode", "dark")
    st.session_state["theme_mode"] = "light" if cur == "dark" else "dark"


def _render_features_block() -> None:
    st.markdown("## Core Capabilities")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.markdown(
            '<div class="saas-card"><h4>A. Evaluate</h4>'
            '<p class="muted-text">Measure correctness, relevance, faithfulness, hallucinations, citations, and latency SLAs.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(eval_illustration_svg(), unsafe_allow_html=True)
    with f2:
        st.markdown(
            '<div class="saas-card"><h4>B. Monitor</h4>'
            '<p class="muted-text">Track agent runs, nested tool calls, latency waterfalls, errors, and Langfuse sync delivery.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(observability_svg(), unsafe_allow_html=True)
    with f3:
        st.markdown(
            '<div class="saas-card"><h4>C. Compare</h4>'
            '<p class="muted-text">Run independent A/B prompt versions and model comparisons with regression detection.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(agent_connect_svg(), unsafe_allow_html=True)
    with f4:
        st.markdown(
            '<div class="saas-card"><h4>D. Improve</h4>'
            '<p class="muted-text">Pinpoint failed test cases, inspect ungrounded claims, and export audit-ready reports.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="saas-card" style="text-align:center;padding:1.25rem;">'
            '<b style="color:#22C55E;">26 Benchmark Cases</b><br>'
            '<span class="muted-text">Across 5 core reliability categories</span></div>',
            unsafe_allow_html=True,
        )


def _render_use_cases_block() -> None:
    st.markdown("## Built For Every Agent Workflow")
    uc_cols = st.columns(3)
    use_cases = [
        ("AI Chatbots", "Verify helpfulness, tone, and guardrail safety before shipping prompt updates."),
        ("RAG Applications", "Measure context precision, recall, faithfulness, and citation accuracy."),
        ("Autonomous Agents", "Trace multi-step planners and nested tool executions in one waterfall."),
        ("Research Assistants", "Audit long-context synthesis and detect unsupported numeric claims."),
        ("Customer Support Agents", "Prevent policy hallucinations and ensure PII redaction compliance."),
        ("Coding Agents", "Benchmark debugging guidance, SQL generation, and tool error recovery."),
    ]
    for idx, (u_title, u_desc) in enumerate(use_cases):
        uc_cols[idx % 3].markdown(
            f'<div class="saas-card"><h4>{u_title}</h4><p class="muted-text">{u_desc}</p></div>',
            unsafe_allow_html=True,
        )


def _render_how_it_works_block() -> None:
    st.markdown("## How It Works")
    s1, s2, s3, s4 = st.columns(4)
    steps_data = [
        ("Step 1", "Connect Your AI Agent", "Use built-in NVIDIA profiles, OpenAI/Ollama, or connect an external Python/HTTP agent."),
        ("Step 2", "Run an Evaluation", "Test single prompts or batch benchmarks across 10 quality, grounding, and safety metrics."),
        ("Step 3", "Inspect Results & Traces", "Examine nested span waterfalls, tool I/O, token usage, and Langfuse delivery status."),
        ("Step 4", "Improve Performance", "A/B test prompt revisions, catch regressions, and export CSV/Markdown/JSON reports."),
    ]
    for col, (step_num, title, desc) in zip([s1, s2, s3, s4], steps_data):
        col.markdown(
            f'<div class="saas-card"><span class="mode-pill mode-live">{step_num}</span>'
            f'<h4 style="margin-top:0.6rem;">{title}</h4>'
            f'<p class="muted-text">{desc}</p></div>',
            unsafe_allow_html=True,
        )


def _render_integrations_block() -> None:
    st.markdown("## Supported Integrations")
    i1, i2, i3, i4 = st.columns(4)
    with i1:
        st.markdown(integration_emblem_svg("nvidia"), unsafe_allow_html=True)
        st.caption("OpenAI-compatible inference (`nvidia/nemotron-3.5-super-vl-120b-a12b`) with streaming & reasoning controls.")
    with i2:
        st.markdown(integration_emblem_svg("langfuse"), unsafe_allow_html=True)
        st.caption("Langfuse v5 SDK traces, nested spans, score uploads, and delivery verification.")
    with i3:
        st.markdown(integration_emblem_svg("deepeval"), unsafe_allow_html=True)
        st.caption("DeepEval LLM-as-a-Judge & deterministic Python evaluation metrics.")
    with i4:
        st.markdown(
            '<div class="saas-card" style="padding:0.9rem;"><b>OpenAI • Ollama • External SDK</b><br>'
            '<span class="muted-text">Connect local models or instrument any external agent via HTTP API & Python SDK.</span></div>',
            unsafe_allow_html=True,
        )


def _render_faq_and_footer() -> None:
    st.markdown("---")
    st.markdown("## Frequently Asked Questions")
    with st.expander("Do I need API keys to try AgentLens AI?"):
        st.write(
            "No. Click 'Explore Live Demo' to explore pre-seeded traces, run local deterministic evaluations, "
            "and test built-in demo agents with zero API keys."
        )
    with st.expander("How are my NVIDIA and Langfuse API keys protected?"):
        st.write(
            "Keys are read from your local .env file or entered in password-masked session fields on the server. "
            "They are never stored in SQLite, never committed to git, and never included in logs or reports."
        )
    with st.expander("Can I connect an agent built outside AgentLens AI?"):
        st.write(
            "Yes. Register an external agent under My Agents -> External Integrations to get a unique agent ID "
            "and Bearer token for our Python SDK or HTTP ingestion endpoint."
        )

    st.markdown("---")
    ft1, ft2, ft3, ft4 = st.columns([2, 1, 1, 1])
    ft1.caption("© 2026 AgentLens AI — Build Better AI Agents. Trust Every Response.")
    with ft2.expander("Privacy Policy"):
        st.caption(
            "User passwords are salted and hashed with scrypt. API secrets are kept strictly in .env or "
            "server memory and are never persisted in browser storage or exported reports."
        )
    with ft3.expander("Terms of Service"):
        st.caption(
            "AgentLens AI is provided for evaluating, monitoring, and debugging AI agents. "
            "Users are responsible for external model API usage and compliance with provider terms."
        )
    with ft4.expander("Contact"):
        st.caption("Local workspace support & docs available under Documentation and in README.md.")


def _render_docs_section(on_enter_demo) -> None:
    st.markdown("## AgentLens AI Documentation Quickstart")
    st.markdown(
        """
        <div class="saas-card">
          <h4>Getting Started in 4 Steps</h4>
          <ol>
            <li><b>Create a Free Account</b> (or click <b>Explore Live Demo</b>) to open an isolated workspace.</li>
            <li><b>Connect an AI Provider</b> in Onboarding or Settings (NVIDIA Build, OpenAI, Ollama, or Demo Mode).</li>
            <li><b>Connect an Agent</b> using built-in Agent Playground profiles or External Python SDK / HTTP API.</li>
            <li><b>Evaluate &amp; Monitor</b> with 10 quality/safety metrics, Langfuse trace delivery, A/B experiments, and downloadable reports.</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("External Agent Python SDK Quick Example")
    st.code(
        """from src.external.sdk import AgentLensExternalClient

client = AgentLensExternalClient(
    base_url="http://127.0.0.1:8502",
    agent_id="your_agent_id",
    api_key="agl_ext_your_token",
)
with client.trace_execution(input_text="Summarize Q4 revenue") as run:
    with run.tool_call("sql_tool", input_data={"quarter": "Q4"}) as t:
        t.output = {"revenue": "$1,550,000"}
    run.set_output("Q4 revenue reached $1,550,000.", prompt_tokens=30, completion_tokens=12)""",
        language="python",
    )
    c1, c2 = st.columns(2)
    c1.button("← Back to Landing Overview", key="doc_back", on_click=_set_section, args=("home",))
    if c2.button("Explore Live Demo Now", type="primary", key="doc_demo"):
        on_enter_demo()


def render(on_enter_demo) -> None:
    """Render the responsive public landing page with instant section navigation."""
    section = st.session_state.get("landing_section", "home")

    # Top Navigation Bar
    nav_cols = st.columns([2.0, 0.75, 0.85, 1.05, 1.05, 1.05, 0.85, 0.85, 1.25])
    with nav_cols[0]:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;">'
            f'{brand_logo_svg(32)}'
            f'<span style="font-size:1.18rem;font-weight:800;">AgentLens <span style="color:#3B82F6;">AI</span></span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    nav_cols[1].button(
        "Home",
        key="ln_home",
        type="primary" if section == "home" else "secondary",
        width="stretch",
        on_click=_set_section,
        args=("home",),
    )
    nav_cols[2].button(
        "Features",
        key="ln_feat",
        type="primary" if section == "features" else "secondary",
        width="stretch",
        on_click=_set_section,
        args=("features",),
    )
    nav_cols[3].button(
        "How It Works",
        key="ln_how",
        type="primary" if section == "how" else "secondary",
        width="stretch",
        on_click=_set_section,
        args=("how",),
    )
    nav_cols[4].button(
        "Integrations",
        key="ln_int",
        type="primary" if section == "integrations" else "secondary",
        width="stretch",
        on_click=_set_section,
        args=("integrations",),
    )
    nav_cols[5].button(
        "Documentation",
        key="ln_doc",
        type="primary" if section == "docs" else "secondary",
        width="stretch",
        on_click=_set_section,
        args=("docs",),
    )
    cur_t = st.session_state.get("theme_mode", "dark")
    nav_cols[6].button(
        "Light" if cur_t == "dark" else "Dark",
        key="ln_theme_btn",
        width="stretch",
        on_click=_toggle_landing_theme,
        help="Switch between Light and Dark mode",
    )
    if nav_cols[7].button("Sign In", key="ln_signin", width="stretch"):
        _go("auth", "signin")
    if nav_cols[8].button("Get Started Free", type="primary", key="ln_signup", width="stretch"):
        _go("auth", "signup")

    st.divider()

    # Dedicated views when user clicks top-bar sections
    if section == "features":
        _render_features_block()
        st.markdown("---")
        _render_use_cases_block()
        b1, b2, _ = st.columns([1.2, 1.2, 2])
        b1.button("← Back to Home", key="feat_back", on_click=_set_section, args=("home",))
        if b2.button("Explore Live Demo", type="primary", key="feat_demo"):
            on_enter_demo()
        _render_faq_and_footer()
        return

    if section == "how":
        st.markdown(onboarding_svg(), unsafe_allow_html=True)
        _render_how_it_works_block()
        b1, b2, _ = st.columns([1.2, 1.2, 2])
        b1.button("← Back to Home", key="how_back", on_click=_set_section, args=("home",))
        if b2.button("Get Started Free", type="primary", key="how_signup"):
            _go("auth", "signup")
        _render_faq_and_footer()
        return

    if section == "integrations":
        _render_integrations_block()
        st.markdown("---")
        i_left, i_right = st.columns(2)
        with i_left:
            st.markdown(
                """
                <div class="saas-card">
                  <h4>NVIDIA Build &amp; OpenAI-Compatible Inference</h4>
                  <p class="muted-text">Run live streaming and non-streaming evaluations with <code>nvidia/nemotron-3.5-super-vl-120b-a12b</code>, OpenAI, or local Ollama models.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with i_right:
            st.markdown(
                """
                <div class="saas-card">
                  <h4>Langfuse v5 + External Python SDK &amp; HTTP API</h4>
                  <p class="muted-text">Capture traces and nested tool spans from external agents via Bearer-authenticated HTTP or Python SDK, synced directly to Langfuse Cloud.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        b1, b2, _ = st.columns([1.2, 1.2, 2])
        b1.button("← Back to Home", key="int_back", on_click=_set_section, args=("home",))
        if b2.button("Explore Live Demo", type="primary", key="int_demo"):
            on_enter_demo()
        _render_faq_and_footer()
        return

    if section == "docs":
        _render_docs_section(on_enter_demo)
        _render_faq_and_footer()
        return

    # --- Default "home" view: Full SaaS Landing Overview ---
    h_left, h_right = st.columns([1.05, 1.15], gap="large")
    with h_left:
        st.markdown(
            '<span class="mode-pill mode-live">AI AGENT EVALUATION & OBSERVABILITY PLATFORM</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="hero-title">Build Better AI Agents.<br><span class="hero-highlight">Trust Every Response.</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="hero-sub">'
            "Evaluate, monitor and improve your AI agents from one intelligent workspace. "
            "Detect hallucinations, analyze execution traces and measure performance with confidence."
            "</div>",
            unsafe_allow_html=True,
        )
        cta1, cta2, cta3 = st.columns([1.2, 1.3, 1.0])
        if cta1.button("Get Started Free", type="primary", key="hero_cta_free", width="stretch"):
            _go("auth", "signup")
        if cta2.button("Explore Live Demo", key="hero_cta_demo", width="stretch"):
            on_enter_demo()
        if cta3.button("Sign In", key="hero_cta_signin", width="stretch"):
            _go("auth", "signin")

        st.caption(
            "Built for AI Engineers, LLM & RAG Developers, QA Teams, and Product Builders. "
            "Works out of the box in Demo Mode or with NVIDIA Build, Langfuse, and DeepEval."
        )

    with h_right:
        st.markdown(hero_monitoring_svg(), unsafe_allow_html=True)

    st.markdown("### Inside the AgentLens Workspace")
    p1, p2 = st.columns([1.25, 1], gap="large")
    with p1:
        st.markdown(dashboard_preview_svg(), unsafe_allow_html=True)
    with p2:
        st.markdown(
            """
            <div class="saas-card-accent">
              <h4>Why Teams Use AgentLens AI</h4>
              <p class="muted-text">Stop guessing whether prompt changes or new models improve your AI agents.</p>
              <ul>
                <li><b>Connect Any Agent:</b> Built-in NVIDIA Nemotron profiles or external Python / HTTP agents.</li>
                <li><b>Grounded Evaluations:</b> Combine fast deterministic Python checks with DeepEval LLM-as-a-Judge.</li>
                <li><b>Full Execution Visibility:</b> Inspect nested tool calls, span waterfalls, latency, and verified token usage.</li>
                <li><b>Langfuse Sync Transparency:</b> Always know which traces are local vs. verified in Langfuse Cloud.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    _render_features_block()
    st.markdown("---")
    _render_how_it_works_block()
    st.markdown("---")
    _render_integrations_block()
    st.markdown("---")
    _render_use_cases_block()
    _render_faq_and_footer()
