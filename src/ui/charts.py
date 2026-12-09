"""Interactive Light/Dark-aware Plotly charts with adjustment toolbars removed."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


SPAN_COLORS: Dict[str, str] = {
    "guardrail": "#F59E0B",
    "retriever": "#06B6D4",
    "tool": "#8B5CF6",
    "generation": "#3B82F6",
    "agent": "#22C55E",
    "span": "#64748B",
}

PLOTLY_CONFIG: Dict[str, Any] = {
    "displayModeBar": False,
    "displaylogo": False,
    "scrollZoom": False,
}


def _is_light() -> bool:
    try:
        return str(st.session_state.get("theme_mode", "dark")).lower() == "light"
    except Exception:
        return False


def _apply_theme(fig: go.Figure, *, height: int = 320) -> go.Figure:
    """Apply active Light/Dark colors, lock axis zoom/pan adjustments, and ensure visible text."""
    light = _is_light()
    text_color = "#0F172A" if light else "#FFFFFF"
    grid_color = "#E2E8F0" if light else "#1E293B"
    paper_bg = "#FFFFFF" if light else "#0D1424"
    plot_bg = "#F8FAFC" if light else "#080B12"
    template = "plotly_white" if light else "plotly_dark"

    fig.update_layout(
        template=template,
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font=dict(color=text_color),
        title_font=dict(color=text_color),
        legend=dict(font=dict(color=text_color)),
        dragmode=False,
        height=height,
    )
    fig.update_xaxes(fixedrange=True, color=text_color, gridcolor=grid_color, tickfont=dict(color=text_color), title_font=dict(color=text_color))
    fig.update_yaxes(fixedrange=True, color=text_color, gridcolor=grid_color, tickfont=dict(color=text_color), title_font=dict(color=text_color))
    return fig


def plot_trace_trends(traces: List[Dict[str, Any]]) -> go.Figure:
    """Plot daily trace volume and error counts over time."""
    if not traces:
        fig = go.Figure()
        fig.update_layout(title="Execution Trends (No Data)")
        return _apply_theme(fig, height=320)

    df = pd.DataFrame(traces)
    df["date"] = pd.to_datetime(df["started_at"], errors="coerce").dt.strftime("%Y-%m-%d")
    grouped = (
        df.groupby("date", as_index=False)
        .agg(
            total=("id", "count"),
            errors=("status", lambda s: int((s == "error").sum())),
        )
        .sort_values("date")
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(x=grouped["date"], y=grouped["total"], name="Total", marker_color="#3B82F6"))
    fig.add_trace(go.Bar(x=grouped["date"], y=grouped["errors"], name="Errors", marker_color="#EF4444"))
    fig.update_layout(
        title="Execution Trends",
        barmode="overlay",
        xaxis_title="Date",
        xaxis=dict(type="category"),
        yaxis_title="Executions",
        margin=dict(l=20, r=20, t=45, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_theme(fig, height=320)


def plot_latency_by_agent(traces: List[Dict[str, Any]]) -> go.Figure:
    """Plot latency distribution box per agent."""
    if not traces:
        fig = go.Figure()
        fig.update_layout(title="Latency Distribution (No Data)")
        return _apply_theme(fig, height=320)

    df = pd.DataFrame(traces)
    fig = px.box(
        df,
        x="agent_name",
        y="latency_ms",
        color="agent_name",
        points="all",
        title="Latency Distribution (ms)",
        labels={"agent_name": "Agent", "latency_ms": "Latency (ms)"},
        color_discrete_sequence=["#3B82F6", "#22C55E", "#F59E0B", "#06B6D4"],
    )
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=45, b=25))
    return _apply_theme(fig, height=320)


def plot_agent_performance(agent_rows: List[Dict[str, Any]]) -> go.Figure:
    """Plot success rate & execution count across agents."""
    if not agent_rows:
        fig = go.Figure()
        fig.update_layout(title="Agent Performance (No Data)")
        return _apply_theme(fig, height=320)

    rows = []
    for a in agent_rows:
        tc = int(a.get("trace_count", 0))
        ec = int(a.get("error_count", 0))
        sr = ((tc - ec) / tc * 100.0) if tc > 0 else 0.0
        rows.append({"Agent": a["name"], "Success Rate (%)": round(sr, 1), "Executions": tc})
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Agent",
        y="Success Rate (%)",
        color="Executions",
        text="Success Rate (%)",
        title="Agent Success Rate (%)",
        color_continuous_scale="Blues",
        range_y=[0, 110],
    )
    fig.update_layout(margin=dict(l=20, r=20, t=45, b=25))
    return _apply_theme(fig, height=320)


def plot_eval_score_trends(runs: List[Dict[str, Any]]) -> go.Figure:
    """Plot evaluation average score and pass rate progression across runs."""
    if not runs:
        fig = go.Figure()
        fig.update_layout(title="Evaluation Score Trends (No Runs)")
        return _apply_theme(fig, height=320)

    ordered = list(reversed(runs[-15:]))
    df = pd.DataFrame(ordered)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["name"],
            y=df["avg_score"],
            mode="lines+markers",
            name="Avg Score",
            line=dict(color="#3B82F6", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["name"],
            y=df["pass_rate"],
            mode="lines+markers",
            name="Pass Rate",
            line=dict(color="#22C55E", width=2.5),
        )
    )
    fig.update_layout(
        title="Evaluation Score Trends",
        yaxis=dict(range=[0, 1.08], title="Score / Pass Rate"),
        margin=dict(l=20, r=20, t=45, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_theme(fig, height=320)


def plot_failure_distribution(traces: List[Dict[str, Any]]) -> go.Figure:
    """Plot status & failure distribution across executions."""
    if not traces:
        fig = go.Figure()
        fig.update_layout(title="Failure Distribution (No Data)")
        return _apply_theme(fig, height=320)

    df = pd.DataFrame(traces)
    counts = df["status"].value_counts().reset_index()
    counts.columns = ["status", "count"]
    color_map = {"ok": "#22C55E", "error": "#EF4444"}
    fig = px.pie(
        counts,
        names="status",
        values="count",
        hole=0.52,
        title="Execution Status & Failure Distribution",
        color="status",
        color_discrete_map=color_map,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=45, b=25))
    return _apply_theme(fig, height=320)


def plot_model_usage(traces: List[Dict[str, Any]]) -> go.Figure:
    """Plot execution count and token usage by model."""
    if not traces:
        fig = go.Figure()
        fig.update_layout(title="Model Usage (No Data)")
        return _apply_theme(fig, height=320)

    df = pd.DataFrame(traces)
    df["model_label"] = df["agent_model"].fillna("unknown").replace("", "unknown")
    grouped = df.groupby("model_label", as_index=False).agg(
        executions=("id", "count"),
        tokens=("total_tokens", "sum"),
    )
    fig = px.bar(
        grouped,
        x="model_label",
        y="executions",
        color="tokens",
        text="executions",
        title="Model Usage (Executions & Tokens)",
        labels={"model_label": "Model", "executions": "Executions"},
        color_continuous_scale="Blues",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=45, b=25))
    return _apply_theme(fig, height=320)


def plot_token_cost_by_agent(agent_rows: List[Dict[str, Any]]) -> go.Figure:
    """Plot cumulative tokens per agent."""
    if not agent_rows:
        fig = go.Figure()
        fig.update_layout(title="Token Usage by Agent (No Data)")
        return _apply_theme(fig, height=320)

    df = pd.DataFrame(agent_rows)
    fig = px.bar(
        df,
        x="name",
        y="total_tokens",
        color="name",
        text="total_tokens",
        title="Cumulative Tokens Processed per Agent",
        labels={"name": "Agent", "total_tokens": "Total Tokens"},
        color_discrete_sequence=["#3B82F6", "#06B6D4", "#8B5CF6", "#22C55E"],
    )
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=45, b=25))
    return _apply_theme(fig, height=320)


def plot_span_waterfall(spans: List[Dict[str, Any]]) -> go.Figure:
    """Plot a Gantt-style waterfall timeline for spans in a trace."""
    if not spans:
        fig = go.Figure()
        fig.update_layout(title="Span Waterfall (No Spans)")
        return _apply_theme(fig, height=260)

    ordered = list(reversed(spans))
    fig = go.Figure()
    for idx, sp in enumerate(ordered):
        s_type = str(sp.get("span_type", "span")).lower()
        color = "#EF4444" if sp.get("status") == "error" else SPAN_COLORS.get(s_type, "#64748B")
        label = f"{len(ordered) - idx}. {sp['name']} [{s_type}]"
        start_ms = float(sp.get("start_offset_ms", 0.0))
        dur_ms = max(1.0, float(sp.get("duration_ms", 1.0)))
        hover = (
            f"<b>{sp['name']}</b><br>"
            f"Type: {s_type}<br>"
            f"Status: {sp.get('status', 'ok')}<br>"
            f"Start: {start_ms:.1f} ms | Duration: {dur_ms:.1f} ms<br>"
            f"Tokens: {sp.get('prompt_tokens', 0)} in / {sp.get('completion_tokens', 0)} out"
        )
        fig.add_trace(
            go.Bar(
                y=[label],
                x=[dur_ms],
                base=[start_ms],
                orientation="h",
                marker_color=color,
                name=s_type,
                hovertext=hover,
                hoverinfo="text",
                showlegend=False,
                text=f"{dur_ms:.1f} ms",
                textposition="outside",
            )
        )

    fig.update_layout(
        title="Execution Span Waterfall (ms)",
        barmode="stack",
        xaxis_title="Elapsed Time from Trace Start (ms)",
        yaxis_title="",
        margin=dict(l=20, r=40, t=45, b=30),
    )
    return _apply_theme(fig, height=max(260, 75 + 48 * len(spans)))


def plot_eval_metric_bars(metric_summary: List[Dict[str, Any]]) -> go.Figure:
    """Plot DeepEval average scores and pass rates by metric."""
    if not metric_summary:
        fig = go.Figure()
        fig.update_layout(title="Metric Summary (No Data)")
        return _apply_theme(fig, height=320)

    df = pd.DataFrame(metric_summary)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["metric_name"],
            y=df["avg_score"],
            name="Avg Score",
            marker_color="#3B82F6",
            text=[f"{v:.2f}" for v in df["avg_score"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["metric_name"],
            y=df["pass_rate"],
            name="Pass Rate",
            marker_color="#22C55E",
            text=[f"{v:.0%}" for v in df["pass_rate"]],
            textposition="auto",
        )
    )
    fig.add_hline(y=0.70, line_dash="dash", line_color="#F59E0B", annotation_text="0.70 Target")
    fig.update_layout(
        title="Evaluation Metric Performance",
        barmode="group",
        yaxis=dict(range=[0, 1.12], title="Score / Pass Rate"),
        margin=dict(l=20, r=20, t=45, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_theme(fig, height=340)


def plot_category_breakdown(results: List[Dict[str, Any]]) -> go.Figure:
    """Plot average score across benchmark categories."""
    if not results:
        fig = go.Figure()
        fig.update_layout(title="Category Breakdown (No Data)")
        return _apply_theme(fig, height=340)

    df = pd.DataFrame(results)
    grouped = (
        df.groupby("category", as_index=False)
        .agg(avg_score=("score", "mean"), pass_rate=("passed", "mean"))
        .sort_values("avg_score", ascending=True)
    )
    fig = px.bar(
        grouped,
        x="avg_score",
        y="category",
        orientation="h",
        color="pass_rate",
        color_continuous_scale="Blues",
        range_x=[0, 1.1],
        text=[f"{s:.2f} ({p:.0%} pass)" for s, p in zip(grouped["avg_score"], grouped["pass_rate"])],
        title="Evaluation Quality Across Benchmark Categories",
        labels={"avg_score": "Average Score", "category": ""},
    )
    fig.update_layout(margin=dict(l=20, r=30, t=45, b=25))
    return _apply_theme(fig, height=340)


def plot_eval_radar_comparison(
    metric_diffs: List[Dict[str, Any]], base_name: str, cand_name: str
) -> go.Figure:
    """Radar chart comparing baseline vs candidate evaluation runs."""
    if not metric_diffs:
        fig = go.Figure()
        fig.update_layout(title="Run Comparison Radar (No Data)")
        return _apply_theme(fig, height=360)

    categories = [m["metric_name"] for m in metric_diffs]
    base_vals = [m["baseline_score"] for m in metric_diffs]
    cand_vals = [m["candidate_score"] for m in metric_diffs]

    categories_closed = categories + [categories[0]]
    base_closed = base_vals + [base_vals[0]]
    cand_closed = cand_vals + [cand_vals[0]]

    light = _is_light()
    text_color = "#0F172A" if light else "#FFFFFF"
    grid_color = "#CBD5E1" if light else "#334155"
    polar_bg = "#F8FAFC" if light else "#080B12"

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=base_closed,
            theta=categories_closed,
            fill="toself",
            name=f"Baseline: {base_name}",
            line_color="#64748B",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=cand_closed,
            theta=categories_closed,
            fill="toself",
            name=f"Candidate: {cand_name}",
            line_color="#3B82F6",
        )
    )
    fig.update_layout(
        title="Multi-Metric Radar Comparison",
        polar=dict(
            bgcolor=polar_bg,
            radialaxis=dict(visible=True, range=[0, 1], color=text_color, gridcolor=grid_color),
            angularaxis=dict(color=text_color, gridcolor=grid_color),
        ),
        margin=dict(l=40, r=40, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return _apply_theme(fig, height=380)
