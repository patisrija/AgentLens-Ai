"""Original license-safe SVG visual assets for AgentLens AI landing, onboarding, integrations, and empty states."""

from __future__ import annotations


def brand_logo_svg(width: int = 34) -> str:
    return f"""
    <svg width="{width}" height="{width}" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect width="40" height="40" rx="10" fill="#121C30" stroke="#3B82F6" stroke-width="1.5"/>
      <circle cx="20" cy="20" r="9" stroke="#3B82F6" stroke-width="2.2"/>
      <circle cx="20" cy="20" r="3.5" fill="#22C55E"/>
      <path d="M26.5 26.5L32 32" stroke="#3B82F6" stroke-width="2.4" stroke-linecap="round"/>
      <circle cx="11" cy="11" r="2" fill="#3B82F6"/>
      <circle cx="29" cy="11" r="2" fill="#94A3B8"/>
    </svg>
    """


def hero_monitoring_svg() -> str:
    """1. Futuristic AI agent monitoring workspace with interconnected nodes & data streams."""
    return """
    <svg viewBox="0 0 540 310" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="2" y="2" width="536" height="306" rx="16" fill="#0D1424" stroke="#1E3A8A" stroke-width="1.5"/>
      <path d="M24 52 H516" stroke="#1E293B" stroke-width="1"/>
      <circle cx="28" cy="28" r="5" fill="#EF4444"/>
      <circle cx="46" cy="28" r="5" fill="#F59E0B"/>
      <circle cx="64" cy="28" r="5" fill="#22C55E"/>
      <text x="90" y="32" fill="#94A3B8" font-size="11" font-family="sans-serif">AgentLens AI — Live Agent Telemetry Mesh</text>
      <!-- Central Hub -->
      <rect x="210" y="108" width="120" height="72" rx="12" fill="#121C30" stroke="#3B82F6" stroke-width="2"/>
      <text x="270" y="139" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="bold" font-family="sans-serif">AgentLens Core</text>
      <text x="270" y="157" text-anchor="middle" fill="#22C55E" font-size="10" font-family="sans-serif">Trace + Eval Active</text>
      <!-- Left Agent Nodes -->
      <rect x="34" y="76" width="120" height="44" rx="9" fill="#121C30" stroke="#334155"/>
      <text x="94" y="96" text-anchor="middle" fill="#FFFFFF" font-size="11" font-family="sans-serif">NVIDIA Nemotron</text>
      <text x="94" y="111" text-anchor="middle" fill="#3B82F6" font-size="9" font-family="sans-serif">120B Live Inference</text>
      <rect x="34" y="140" width="120" height="44" rx="9" fill="#121C30" stroke="#334155"/>
      <text x="94" y="160" text-anchor="middle" fill="#FFFFFF" font-size="11" font-family="sans-serif">External Python SDK</text>
      <text x="94" y="175" text-anchor="middle" fill="#22C55E" font-size="9" font-family="sans-serif">Tool + Span Stream</text>
      <rect x="34" y="204" width="120" height="44" rx="9" fill="#121C30" stroke="#334155"/>
      <text x="94" y="224" text-anchor="middle" fill="#FFFFFF" font-size="11" font-family="sans-serif">RAG Pipeline</text>
      <text x="94" y="239" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="sans-serif">Context Grounding</text>
      <!-- Right Output Nodes -->
      <rect x="386" y="84" width="122" height="52" rx="9" fill="#121C30" stroke="#22C55E"/>
      <text x="447" y="106" text-anchor="middle" fill="#FFFFFF" font-size="11" font-family="sans-serif">DeepEval Scorer</text>
      <text x="447" y="123" text-anchor="middle" fill="#22C55E" font-size="10" font-family="sans-serif">Faithfulness &amp; Safety</text>
      <rect x="386" y="162" width="122" height="52" rx="9" fill="#121C30" stroke="#3B82F6"/>
      <text x="447" y="184" text-anchor="middle" fill="#FFFFFF" font-size="11" font-family="sans-serif">Langfuse Traces</text>
      <text x="447" y="201" text-anchor="middle" fill="#60A5FA" font-size="10" font-family="sans-serif">Spans &amp; Delivery Sync</text>
      <!-- Connectors -->
      <path d="M154 98 C182 98, 182 132, 210 132" stroke="#3B82F6" stroke-width="2"/>
      <path d="M154 162 L210 148" stroke="#22C55E" stroke-width="2"/>
      <path d="M154 226 C182 226, 182 164, 210 164" stroke="#64748B" stroke-width="1.8" stroke-dasharray="4 3"/>
      <path d="M330 132 C358 132, 358 110, 386 110" stroke="#22C55E" stroke-width="2"/>
      <path d="M330 156 C358 156, 358 188, 386 188" stroke="#3B82F6" stroke-width="2"/>
      <!-- Bottom Status Bar -->
      <rect x="34" y="264" width="474" height="26" rx="6" fill="#080B12" stroke="#1E293B"/>
      <circle cx="50" cy="277" r="4" fill="#22C55E"/>
      <text x="62" y="281" fill="#94A3B8" font-size="10" font-family="sans-serif">Real-Time Ingestion: PostgreSQL + Langfuse v5 | Zero-Key Demo &amp; Live NVIDIA NIM Supported</text>
    </svg>
    """


def dashboard_preview_svg() -> str:
    """5. Dark SaaS analytics dashboard preview illustration."""
    return """
    <svg viewBox="0 0 540 280" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="2" y="2" width="536" height="276" rx="14" fill="#0D1424" stroke="#334155"/>
      <!-- Sidebar strip -->
      <rect x="12" y="14" width="94" height="252" rx="8" fill="#080B12"/>
      <rect x="22" y="28" width="74" height="16" rx="4" fill="#2563EB"/>
      <rect x="22" y="54" width="64" height="10" rx="3" fill="#1E293B"/>
      <rect x="22" y="72" width="58" height="10" rx="3" fill="#1E293B"/>
      <rect x="22" y="90" width="68" height="10" rx="3" fill="#1E293B"/>
      <rect x="22" y="108" width="52" height="10" rx="3" fill="#1E293B"/>
      <!-- Metric Cards -->
      <rect x="118" y="14" width="96" height="54" rx="8" fill="#121C30" stroke="#1E3A8A"/>
      <text x="128" y="32" fill="#94A3B8" font-size="9" font-family="sans-serif">EXECUTIONS</text>
      <text x="128" y="52" fill="#FFFFFF" font-size="15" font-weight="bold" font-family="sans-serif">Tracked</text>
      <rect x="224" y="14" width="96" height="54" rx="8" fill="#121C30" stroke="#1E3A8A"/>
      <text x="234" y="32" fill="#94A3B8" font-size="9" font-family="sans-serif">QUALITY</text>
      <text x="234" y="52" fill="#22C55E" font-size="15" font-weight="bold" font-family="sans-serif">Scored</text>
      <rect x="330" y="14" width="96" height="54" rx="8" fill="#121C30" stroke="#1E3A8A"/>
      <text x="340" y="32" fill="#94A3B8" font-size="9" font-family="sans-serif">LATENCY</text>
      <text x="340" y="52" fill="#3B82F6" font-size="15" font-weight="bold" font-family="sans-serif">Timed ms</text>
      <rect x="436" y="14" width="92" height="54" rx="8" fill="#121C30" stroke="#1E3A8A"/>
      <text x="446" y="32" fill="#94A3B8" font-size="9" font-family="sans-serif">LANGFUSE</text>
      <text x="446" y="52" fill="#22C55E" font-size="15" font-weight="bold" font-family="sans-serif">Synced</text>
      <!-- Chart Panel -->
      <rect x="118" y="80" width="250" height="186" rx="10" fill="#121C30" stroke="#1E293B"/>
      <text x="132" y="100" fill="#E2E8F0" font-size="10" font-family="sans-serif">Quality &amp; Trace Trends</text>
      <rect x="138" y="182" width="22" height="64" rx="4" fill="#3B82F6"/>
      <rect x="172" y="160" width="22" height="86" rx="4" fill="#3B82F6"/>
      <rect x="206" y="142" width="22" height="104" rx="4" fill="#2563EB"/>
      <rect x="240" y="152" width="22" height="94" rx="4" fill="#3B82F6"/>
      <rect x="274" y="128" width="22" height="118" rx="4" fill="#22C55E"/>
      <rect x="308" y="118" width="22" height="128" rx="4" fill="#22C55E"/>
      <!-- Waterfall Panel -->
      <rect x="380" y="80" width="148" height="186" rx="10" fill="#121C30" stroke="#1E293B"/>
      <text x="392" y="100" fill="#E2E8F0" font-size="10" font-family="sans-serif">Span Waterfall</text>
      <rect x="392" y="118" width="42" height="16" rx="4" fill="#F59E0B"/>
      <rect x="410" y="144" width="66" height="16" rx="4" fill="#06B6D4"/>
      <rect x="424" y="170" width="54" height="16" rx="4" fill="#8B5CF6"/>
      <rect x="444" y="196" width="72" height="16" rx="4" fill="#3B82F6"/>
      <rect x="392" y="222" width="124" height="16" rx="4" fill="#22C55E"/>
    </svg>
    """


def eval_illustration_svg() -> str:
    """2. AI Evaluation quality scoring & hallucination analysis illustration."""
    return """
    <svg viewBox="0 0 260 120" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="2" y="2" width="256" height="116" rx="12" fill="#0D1424" stroke="#1E3A8A"/>
      <circle cx="58" cy="60" r="34" stroke="#1E293B" stroke-width="7"/>
      <path d="M58 26 A34 34 0 1 1 28 76" stroke="#22C55E" stroke-width="7" stroke-linecap="round"/>
      <text x="58" y="64" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="bold" font-family="sans-serif">SCORE</text>
      <rect x="112" y="26" width="126" height="16" rx="4" fill="#121C30"/>
      <rect x="112" y="26" width="104" height="16" rx="4" fill="#3B82F6"/>
      <text x="116" y="38" fill="#FFFFFF" font-size="9" font-family="sans-serif">Faithfulness</text>
      <rect x="112" y="52" width="126" height="16" rx="4" fill="#121C30"/>
      <rect x="112" y="52" width="114" height="16" rx="4" fill="#22C55E"/>
      <text x="116" y="64" fill="#FFFFFF" font-size="9" font-family="sans-serif">Hallucination Guard</text>
      <rect x="112" y="78" width="126" height="16" rx="4" fill="#121C30"/>
      <rect x="112" y="78" width="96" height="16" rx="4" fill="#F59E0B"/>
      <text x="116" y="90" fill="#FFFFFF" font-size="9" font-family="sans-serif">Relevance &amp; SLA</text>
    </svg>
    """


def observability_svg() -> str:
    """3. Observability traces, spans and execution flow illustration."""
    return """
    <svg viewBox="0 0 260 120" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="2" y="2" width="256" height="116" rx="12" fill="#0D1424" stroke="#1E3A8A"/>
      <rect x="20" y="20" width="220" height="14" rx="4" fill="#121C30" stroke="#3B82F6"/>
      <text x="28" y="30" fill="#FFFFFF" font-size="9" font-family="sans-serif">trace: agent_run</text>
      <rect x="36" y="44" width="74" height="14" rx="4" fill="#06B6D4"/>
      <text x="42" y="54" fill="#080B12" font-size="8" font-weight="bold" font-family="sans-serif">retriever</text>
      <rect x="78" y="66" width="84" height="14" rx="4" fill="#8B5CF6"/>
      <text x="84" y="76" fill="#FFFFFF" font-size="8" font-weight="bold" font-family="sans-serif">tool_call</text>
      <rect x="128" y="88" width="108" height="14" rx="4" fill="#22C55E"/>
      <text x="134" y="98" fill="#080B12" font-size="8" font-weight="bold" font-family="sans-serif">llm_synthesis</text>
    </svg>
    """


def agent_connect_svg() -> str:
    """4. External AI agent nodes connecting to AgentLens monitoring platform."""
    return """
    <svg viewBox="0 0 260 120" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="2" y="2" width="256" height="116" rx="12" fill="#0D1424" stroke="#1E3A8A"/>
      <rect x="18" y="22" width="76" height="28" rx="6" fill="#121C30" stroke="#3B82F6"/>
      <text x="56" y="40" text-anchor="middle" fill="#FFFFFF" font-size="9" font-family="sans-serif">Python SDK</text>
      <rect x="18" y="68" width="76" height="28" rx="6" fill="#121C30" stroke="#22C55E"/>
      <text x="56" y="86" text-anchor="middle" fill="#FFFFFF" font-size="9" font-family="sans-serif">HTTP API</text>
      <path d="M94 36 L146 56 M94 82 L146 64" stroke="#3B82F6" stroke-width="2"/>
      <rect x="146" y="38" width="96" height="44" rx="8" fill="#121C30" stroke="#22C55E" stroke-width="1.8"/>
      <text x="194" y="57" text-anchor="middle" fill="#FFFFFF" font-size="10" font-weight="bold" font-family="sans-serif">AgentLens</text>
      <text x="194" y="72" text-anchor="middle" fill="#22C55E" font-size="8" font-family="sans-serif">Bearer Auth + Eval</text>
    </svg>
    """


def onboarding_svg() -> str:
    """6. Guided onboarding workflow illustration."""
    return """
    <svg viewBox="0 0 420 96" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="2" y="2" width="416" height="92" rx="12" fill="#0D1424" stroke="#1E3A8A"/>
      <circle cx="58" cy="48" r="20" fill="#121C30" stroke="#3B82F6" stroke-width="2"/>
      <text x="58" y="52" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="bold" font-family="sans-serif">1</text>
      <text x="58" y="80" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="sans-serif">Provider</text>
      <path d="M84 48 H174" stroke="#3B82F6" stroke-width="2" stroke-dasharray="4 3"/>
      <circle cx="204" cy="48" r="20" fill="#121C30" stroke="#3B82F6" stroke-width="2"/>
      <text x="204" y="52" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="bold" font-family="sans-serif">2</text>
      <text x="204" y="80" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="sans-serif">Agent</text>
      <path d="M230 48 H320" stroke="#22C55E" stroke-width="2" stroke-dasharray="4 3"/>
      <circle cx="350" cy="48" r="20" fill="#121C30" stroke="#22C55E" stroke-width="2"/>
      <text x="350" y="52" text-anchor="middle" fill="#22C55E" font-size="12" font-weight="bold" font-family="sans-serif">3</text>
      <text x="350" y="80" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="sans-serif">Evaluate</text>
    </svg>
    """


def integration_emblem_svg(kind: str) -> str:
    """7. Clean vector emblems for NVIDIA Build, Langfuse, and DeepEval integrations."""
    colors = {
        "nvidia": ("#22C55E", "NV", "NVIDIA Build AI"),
        "langfuse": ("#3B82F6", "LF", "Langfuse v5"),
        "deepeval": ("#F59E0B", "DE", "DeepEval"),
    }
    accent, code, label = colors.get(kind, ("#3B82F6", "AI", "Integration"))
    return f"""
    <svg viewBox="0 0 220 64" width="100%" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="1" y="1" width="218" height="62" rx="10" fill="#121C30" stroke="{accent}" stroke-opacity="0.5"/>
      <rect x="12" y="14" width="36" height="36" rx="8" fill="#080B12" stroke="{accent}"/>
      <text x="30" y="37" text-anchor="middle" fill="{accent}" font-size="13" font-weight="bold" font-family="sans-serif">{code}</text>
      <text x="62" y="36" fill="#FFFFFF" font-size="13" font-weight="bold" font-family="sans-serif">{label}</text>
    </svg>
    """


def empty_state_svg(kind: str) -> str:
    """8. Empty state illustrations for no_agents, no_evaluations, no_traces, no_reports."""
    titles = {
        "no_agents": ("No Agents Connected Yet", "Connect a built-in NVIDIA profile or register an external agent."),
        "no_evaluations": ("No Evaluation Runs Yet", "Select a benchmark or custom prompt to generate your first scorecard."),
        "no_traces": ("No Traces Recorded Yet", "Run an agent in Playground or send an external execution to inspect spans."),
        "no_reports": ("No Reports Generated Yet", "Generate an agent, benchmark, trace, or comparison report below."),
    }
    title, subtitle = titles.get(kind, ("Nothing Here Yet", "Run your first workflow to populate this view."))
    return f"""
    <div class="empty-state-box">
      <svg width="68" height="68" viewBox="0 0 68 68" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="34" cy="34" r="30" fill="#1E293B" fill-opacity="0.18" stroke="#3B82F6" stroke-width="1.5" stroke-dasharray="5 4"/>
        <circle cx="34" cy="34" r="12" stroke="#64748B" stroke-width="1.8"/>
        <path d="M34 28 V40 M28 34 H40" stroke="#3B82F6" stroke-width="2" stroke-linecap="round"/>
      </svg>
      <h4 style="margin:0.6rem 0 0.25rem 0;">{title}</h4>
      <p class="muted-text" style="margin:0;">{subtitle}</p>
    </div>
    """
