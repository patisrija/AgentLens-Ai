"""Reports & Analytics page: Generate and download all 8 report types in CSV, Markdown, and JSON."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.auth.service import AuthContext
from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.evaluation.regression import compare_eval_runs
from src.ui.assets import empty_state_svg
from src.ui.reports import build_report_bundle


REPORT_TYPES = [
    "Agent Performance Report",
    "Evaluation Report",
    "Benchmark Report",
    "Prompt Comparison Report",
    "Model Comparison Report",
    "Trace Report",
    "Error Analysis Report",
    "Token Usage Report",
]


def render(repo: AgentLensRepository, settings: AppSettings, auth_ctx: AuthContext) -> None:
    st.title("Reports & Analytics")
    st.caption(
        "Generate and export audit-ready workspace reports in CSV, Markdown, and JSON (all secrets excluded)."
    )

    agents = repo.get_agent_summary()
    traces = repo.list_traces(limit=500)
    runs = repo.list_eval_runs()
    results = repo.get_eval_results(runs[0]["id"]) if runs else []
    metric_summary = repo.get_run_metric_summary(runs[0]["id"]) if runs else []
    diff = compare_eval_runs(repo, runs[1]["id"], runs[0]["id"]) if len(runs) >= 2 else None

    c1, c2 = st.columns([2, 1])
    report_type = c1.selectbox("Select Report Type", REPORT_TYPES, key="rpt_type_sel")
    fmt_preview = c2.selectbox("Preview Format", ["Markdown", "CSV", "JSON"], key="rpt_fmt_sel")

    if st.button("Generate Report", type="primary", key="rpt_generate_btn"):
        bundle = build_report_bundle(
            report_type,
            agents=agents,
            traces=traces,
            runs=runs,
            results=results,
            metric_summary=metric_summary,
            diff=diff,
        )
        rid = repo.save_report(
            user_id=auth_ctx.user_id,
            report_type=report_type,
            title=f"{report_type} ({auth_ctx.workspace_name})",
            fmt=fmt_preview,
            content_preview=bundle["markdown"] or bundle["csv"] or bundle["json"],
            summary={"traces": len(traces), "runs": len(runs), "agents": len(agents)},
        )
        st.session_state["rpt_active_bundle"] = (report_type, rid, bundle)
        st.success(f"Generated **{report_type}** (`{rid}`).")

    active = st.session_state.get("rpt_active_bundle")
    if active:
        r_type, rid, bundle = active
        st.subheader(f"Report Preview: {r_type}")
        if fmt_preview == "Markdown":
            st.markdown(bundle["markdown"])
        elif fmt_preview == "CSV":
            st.code(bundle["csv"][:5000] or "No tabular rows available for this report.", language="csv")
        else:
            st.code(bundle["json"][:5000], language="json")

        dl1, dl2, dl3 = st.columns(3)
        slug = r_type.lower().replace(" ", "_")
        dl1.download_button(
            "Download CSV",
            data=bundle["csv"] or "empty\n",
            file_name=f"{slug}_{rid}.csv",
            mime="text/csv",
            width="stretch",
        )
        dl2.download_button(
            "Download Markdown",
            data=bundle["markdown"] or f"# {r_type}\nNo data.",
            file_name=f"{slug}_{rid}.md",
            mime="text/markdown",
            width="stretch",
        )
        dl3.download_button(
            "Download JSON",
            data=bundle["json"] or "{}",
            file_name=f"{slug}_{rid}.json",
            mime="application/json",
            width="stretch",
        )

    st.divider()
    st.subheader("Generated Report History")
    history = repo.list_reports()
    if not history:
        st.markdown(empty_state_svg("no_reports"), unsafe_allow_html=True)
    else:
        df_h = pd.DataFrame(history)[["id", "report_type", "title", "format", "created_at"]]
        st.dataframe(df_h, width="stretch", hide_index=True)
