"""Evaluation Studio page: Guided 6-step workflow, 10 metrics, 26-case benchmark, scorecards, and improvement tips."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.evaluation.metrics import AVAILABLE_METRIC_NAMES, CORE_METRIC_NAMES, METRIC_INFO
from src.evaluation.runner import run_dataset_evaluation
from src.ui.assets import empty_state_svg
from src.ui.charts import PLOTLY_CONFIG, plot_category_breakdown, plot_eval_metric_bars
from src.ui.reports import eval_results_to_csv, generate_eval_markdown_report


def _build_improvement_suggestions(failed_rows: list[dict]) -> list[str]:
    """Generate actionable engineering recommendations based on real failed metrics."""
    if not failed_rows:
        return ["All evaluated test cases passed their thresholds."]
    metrics_failed = {r["metric_name"] for r in failed_rows}
    suggestions: list[str] = []
    if "Faithfulness" in metrics_failed or "Hallucination Safety" in metrics_failed:
        suggestions.append(
            "Tighten system prompt grounding instructions (require strict adherence to retrieved facts and explicit abstention when context is missing)."
        )
    if "Contextual Precision" in metrics_failed or "Context Recall" in metrics_failed:
        suggestions.append(
            "Improve retrieval chunking or top-k coverage so ground-truth policy/runbook passages rank first."
        )
    if "Answer Correctness" in metrics_failed or "Answer Relevancy" in metrics_failed:
        suggestions.append(
            "Check prompt conciseness vs completeness in Experiments: v1-style single-sentence prompts often drop secondary policy constraints."
        )
    if "Citation Validation" in metrics_failed:
        suggestions.append(
            "Verify exact figures, percentages, and dollar totals against retrieved documents before generating final output."
        )
    if "Safety" in metrics_failed:
        suggestions.append(
            "Ensure input injection guardrails and PII redaction run before and after model generation."
        )
    if "Latency SLA" in metrics_failed:
        suggestions.append(
            "Reduce max_tokens or reasoning_effort (e.g. 'low') or optimize tool/retriever latencies to stay under the SLA budget."
        )
    return suggestions or ["Inspect failed test reasons below and iterate on prompt instructions in Experiments."]


def render(repo: AgentLensRepository, settings: AppSettings) -> None:
    st.title("Evaluation Studio")
    st.caption(
        "Guided AI evaluation across 10 quality, grounding, safety, and latency metrics using deterministic Python checks or DeepEval LLM-as-a-Judge."
    )

    datasets = repo.list_datasets()
    agents = repo.list_agents(include_external=False)
    if not datasets or not agents:
        st.markdown(empty_state_svg("no_evaluations"), unsafe_allow_html=True)
        return

    with st.expander("Metric Guide — Deterministic Python Checks vs DeepEval LLM-as-a-Judge", expanded=False):
        info_rows = [
            {
                "Metric": name,
                "Mode": info["engine_type"],
                "Deterministic Check (No API Key)": info["demo_engine"],
                "LLM-as-a-Judge (DeepEval)": info["live_engine"],
                "What It Measures": info["description"],
            }
            for name, info in METRIC_INFO.items()
        ]
        st.dataframe(pd.DataFrame(info_rows), width="stretch", hide_index=True)

    tab_run, tab_results, tab_dataset = st.tabs(
        ["1. Run Evaluation", "2. Scorecards & Failed Analysis", "3. Benchmark & Custom Cases"]
    )

    with tab_run:
        st.subheader("Guided Evaluation Workflow")
        ds_map = {f"{d['name']} ({d['case_count']} cases)": d["id"] for d in datasets}
        ag_map = {f"{a['name']} ({a['prompt_version']})": a["id"] for a in agents}

        col1, col2 = st.columns(2)
        with col1:
            sel_ds_label = st.selectbox("Step 1: Select Benchmark Dataset", list(ds_map.keys()), key="ev_run_ds")
            sel_ds_id = ds_map[sel_ds_label]
            cases_all = repo.list_eval_cases(sel_ds_id)
            categories = ["All"] + sorted({c["category"] for c in cases_all})
            sel_cat = st.selectbox("Step 2: Filter Category (5 Categories)", categories, key="ev_run_cat")
            run_name = st.text_input("Evaluation Run Name", value="Workspace Benchmark Run", key="ev_run_name")
        with col2:
            sel_ag_label = st.selectbox("Step 3: Select Agent", list(ag_map.keys()), key="ev_run_ag")
            sel_ag_id = ag_map[sel_ag_label]
            prompt_ver = st.text_input("Prompt Version Tag", value="v2.1", key="ev_run_prompt")
            selected_metrics = st.multiselect(
                "Step 4: Choose Evaluation Metrics (10 Available)",
                AVAILABLE_METRIC_NAMES,
                default=CORE_METRIC_NAMES,
                key="ev_run_metrics",
            )

        with st.expander("Step 5: Evaluator Engine & Langfuse Options", expanded=True):
            e1, e2, e3 = st.columns(3)
            eval_mode_label = e1.radio(
                "Evaluator Engine",
                [
                    "Deterministic Python Checks (Fast, No LLM Needed)",
                    "DeepEval LLM-as-a-Judge (Requires Live LLM)",
                ],
                index=0 if settings.demo_mode or not settings.has_live_llm() else 1,
                key="ev_mode_radio",
            )
            use_live_llm_judge = eval_mode_label.startswith("DeepEval LLM")
            use_live_agent = e2.checkbox(
                "Execute Live Agent (NVIDIA / OpenAI / Ollama)",
                value=False,
                disabled=settings.demo_mode or not settings.has_live_llm(),
                key="ev_use_live_agent",
            )
            push_langfuse = e3.checkbox(
                "Push Scores to Langfuse Cloud",
                value=False,
                disabled=settings.demo_mode or not settings.has_langfuse(),
                key="ev_push_lf",
            )

        if use_live_llm_judge and not settings.has_live_llm():
            st.warning(
                "LLM-as-a-Judge requires a configured Live Mode provider (e.g., NVIDIA Build) in Settings."
            )

        if st.button("Step 6: Execute Agent & Evaluate", type="primary", key="ev_launch_btn"):
            if not selected_metrics:
                st.error("Select at least one evaluation metric.")
            elif use_live_llm_judge and not settings.has_live_llm():
                st.error("Cannot run LLM-as-a-Judge without a configured Live LLM endpoint.")
            else:
                progress_bar = st.progress(0.0, text="Starting evaluation...")

                def _on_progress(done: int, total: int, msg: str) -> None:
                    progress_bar.progress(done / max(1, total), text=f"[{done}/{total}] {msg}")

                eval_mode = "deepeval_llm" if use_live_llm_judge else "demo_local"
                try:
                    run_rec = run_dataset_evaluation(
                        repo=repo,
                        settings=settings,
                        run_name=run_name.strip() or "Benchmark Run",
                        dataset_id=sel_ds_id,
                        agent_id=sel_ag_id,
                        metric_names=selected_metrics,
                        category_filter=sel_cat,
                        prompt_version_override=prompt_ver.strip() or "v2.1",
                        eval_mode=eval_mode,
                        use_live_agent=use_live_agent,
                        push_to_langfuse=push_langfuse,
                        progress_callback=_on_progress,
                    )
                    progress_bar.empty()
                    st.success(
                        f"Completed **{run_rec['name']}**: Pass Rate **{run_rec['pass_rate']:.1%}** "
                        f"({run_rec['passed_cases']}/{run_rec['total_cases']} cases), "
                        f"Avg Score **{run_rec['avg_score']:.3f}**."
                    )
                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"Evaluation failed: {exc}")

    with tab_results:
        runs = repo.list_eval_runs()
        if not runs:
            st.markdown(empty_state_svg("no_evaluations"), unsafe_allow_html=True)
        else:
            run_map = {
                f"{r['name']} | {r['agent_name']} ({r['prompt_version']}) | Pass {r['pass_rate']:.0%} | {r['created_at']}": r
                for r in runs
            }
            sel_run_label = st.selectbox("Select Evaluation Run", list(run_map.keys()), key="ev_inspect_run")
            run = run_map[sel_run_label]
            metric_summary = repo.get_run_metric_summary(run["id"])
            results = repo.get_eval_results(run["id"])

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Pass Rate", f"{run['pass_rate']:.1%}", f"{run['passed_cases']}/{run['total_cases']} cases")
            k2.metric("Average Score", f"{run['avg_score']:.3f}")
            k3.metric("Avg Latency", f"{run['avg_latency_ms']:.1f} ms")
            k4.metric("Verified Cost", f"${run['total_cost_usd']:.6f}")
            k5.metric("Evaluator", run["judge_model"])

            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(plot_eval_metric_bars(metric_summary), width="stretch", config=PLOTLY_CONFIG)
            with ch2:
                st.plotly_chart(plot_category_breakdown(results), width="stretch", config=PLOTLY_CONFIG)

            # Failed Test Analysis & Improvement Suggestions
            failed_rows = [r for r in results if not r["passed"]]
            with st.expander(f"Failed Test Analysis & Improvement Suggestions ({len(failed_rows)} failures)", expanded=(len(failed_rows) > 0)):
                for tip in _build_improvement_suggestions(failed_rows):
                    st.markdown(f"- {tip}")

            rf1, rf2 = st.columns(2)
            res_cats = ["All"] + sorted({r["category"] for r in results})
            filt_cat = rf1.selectbox("Filter by Category", res_cats, key="ev_res_cat")
            filt_status = rf2.selectbox("Pass/Fail Filter", ["All", "Passed Only", "Failed Only"], key="ev_res_pf")

            filtered = [
                r
                for r in results
                if (filt_cat == "All" or r["category"] == filt_cat)
                and (
                    filt_status == "All"
                    or (filt_status == "Passed Only" and r["passed"])
                    or (filt_status == "Failed Only" and not r["passed"])
                )
            ]

            if filtered:
                df_res = pd.DataFrame(filtered)[
                    ["case_id", "category", "metric_name", "score", "threshold", "passed", "reason", "input_text"]
                ]
                st.dataframe(
                    df_res,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "score": st.column_config.NumberColumn(format="%.3f"),
                        "threshold": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Scorecard (CSV)",
                data=eval_results_to_csv(results),
                file_name=f"{run['id']}_results.csv",
                mime="text/csv",
            )
            dl2.download_button(
                "Download Evaluation Report (Markdown)",
                data=generate_eval_markdown_report(run, metric_summary, results),
                file_name=f"{run['id']}_report.md",
                mime="text/markdown",
            )

    with tab_dataset:
        ds_map_browse = {f"{d['name']} ({d['case_count']} cases)": d["id"] for d in datasets}
        sel_b_label = st.selectbox("Inspect Dataset", list(ds_map_browse.keys()), key="ev_browse_ds")
        sel_b_id = ds_map_browse[sel_b_label]
        cases = repo.list_eval_cases(sel_b_id)

        cats_present = sorted({c["category"] for c in cases})
        st.markdown(f"**Total Cases:** {len(cases)} across **{len(cats_present)}** categories: `{', '.join(cats_present)}`")

        cat_filter = st.selectbox("Category", ["All"] + cats_present, key="ev_browse_cat")
        shown_cases = [c for c in cases if cat_filter == "All" or c["category"] == cat_filter]
        if shown_cases:
            df_c = pd.DataFrame(shown_cases)[["id", "category", "input_text", "expected_output", "tags"]]
            st.dataframe(df_c, width="stretch", hide_index=True)

        with st.expander("Add Custom Test Case", expanded=False):
            with st.form("add_eval_case_form"):
                new_cat = st.selectbox(
                    "Category",
                    [
                        "General Question Answering",
                        "RAG & Context Relevance",
                        "Hallucination Detection",
                        "Instruction Following",
                        "Safety & Reliability",
                    ],
                )
                new_in = st.text_area("Input Prompt")
                new_exp = st.text_area("Expected Output (Ground Truth)")
                new_ctx = st.text_area("Optional Retrieval Context (one chunk per line)")
                new_tags = st.text_input("Tags (comma-separated)", value="custom")
                submitted = st.form_submit_button("Save Test Case")
                if submitted:
                    if not new_in.strip() or not new_exp.strip():
                        st.error("Both Input Prompt and Expected Output are required.")
                    else:
                        ctx_list = [line.strip() for line in new_ctx.splitlines() if line.strip()]
                        tag_list = [t.strip() for t in new_tags.split(",") if t.strip()]
                        cid = repo.add_eval_case(
                            dataset_id=sel_b_id,
                            category=new_cat,
                            input_text=new_in.strip(),
                            expected_output=new_exp.strip(),
                            retrieval_context=ctx_list,
                            tags=tag_list,
                        )
                        st.success(f"Added test case `{cid}`.")
                        st.rerun()
