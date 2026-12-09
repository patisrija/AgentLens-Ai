"""Experiments page: Prompt versioning, independent A/B & model runs, side-by-side output, and diff analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import NVIDIA_CURATED_MODELS, AppSettings
from src.db.repository import AgentLensRepository
from src.evaluation.metrics import AVAILABLE_METRIC_NAMES, CORE_METRIC_NAMES
from src.evaluation.regression import compare_eval_runs
from src.evaluation.runner import run_dataset_evaluation
from src.ui.assets import empty_state_svg
from src.ui.charts import PLOTLY_CONFIG, plot_eval_radar_comparison
from src.ui.reports import eval_runs_to_csv, generate_comparison_markdown_report


def render(repo: AgentLensRepository, settings: AppSettings) -> None:
    st.title("Experiments — Prompt & Model Comparison")
    st.caption(
        "Manage prompt versions, independently execute A/B or multi-model runs, compare side-by-side outputs, and detect regressions."
    )

    tab_cmp, tab_ab, tab_prompts = st.tabs(
        ["Compare Runs & Side-by-Side Output", "Run A/B & Model Experiment", "Prompt Version Manager"]
    )

    with tab_cmp:
        runs = repo.list_eval_runs()
        if len(runs) < 2:
            st.markdown(empty_state_svg("no_evaluations"), unsafe_allow_html=True)
            st.info("At least two completed evaluation runs are needed for comparison. Launch an A/B experiment in the next tab.")
        else:
            run_labels = {
                f"{r['name']} ({r['prompt_version']} | {r['judge_model']} | Pass {r['pass_rate']:.0%} | {r['created_at']})": r["id"]
                for r in runs
            }
            keys = list(run_labels.keys())

            c1, c2 = st.columns(2)
            base_label = c1.selectbox("Baseline Run (A)", keys, index=min(1, len(keys) - 1), key="cmp_base")
            cand_label = c2.selectbox("Candidate Run (B)", keys, index=0, key="cmp_cand")

            base_id = run_labels[base_label]
            cand_id = run_labels[cand_label]

            diff = compare_eval_runs(repo, base_id, cand_id)
            if "error" in diff:
                st.error(diff["error"])
            else:
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Pass Rate Delta", f"{diff['candidate_run']['pass_rate']:.1%}", delta=f"{diff['pass_rate_delta']:+.1%}")
                k2.metric("Avg Score Delta", f"{diff['candidate_run']['avg_score']:.3f}", delta=f"{diff['avg_score_delta']:+.3f}")
                k3.metric("Latency Delta", f"{diff['candidate_run']['avg_latency_ms']:.1f} ms", delta=f"{diff['latency_delta_ms']:+.1f} ms", delta_color="inverse")
                k4.metric("Cost Delta (Verified)", f"${diff['candidate_run']['total_cost_usd']:.5f}", delta=f"${diff['cost_delta_usd']:+.5f}", delta_color="inverse")
                k5.metric("Regressed / Improved", f"{diff['regressions']} / {diff['improvements']}")

                col_radar, col_table = st.columns([1.05, 1])
                with col_radar:
                    st.plotly_chart(
                        plot_eval_radar_comparison(
                            diff["metric_diffs"],
                            diff["baseline_run"]["name"],
                            diff["candidate_run"]["name"],
                        ),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
                with col_table:
                    st.subheader("Metric Deltas")
                    df_m = pd.DataFrame(diff["metric_diffs"])
                    st.dataframe(
                        df_m,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "baseline_score": st.column_config.NumberColumn("Baseline", format="%.3f"),
                            "candidate_score": st.column_config.NumberColumn("Candidate", format="%.3f"),
                            "score_delta": st.column_config.NumberColumn("Delta", format="%+.3f"),
                            "baseline_pass_rate": st.column_config.NumberColumn("Base Pass", format="%.1%"),
                            "candidate_pass_rate": st.column_config.NumberColumn("Cand Pass", format="%.1%"),
                            "pass_rate_delta": st.column_config.NumberColumn("Pass Delta", format="%+.1%"),
                        },
                    )

                st.subheader("Side-by-Side Case Output & Diff")
                status_filter = st.selectbox(
                    "Filter Diff Status",
                    ["All", "Regressed", "Improved", "Score Drop", "Score Gain", "Unchanged"],
                    key="cmp_case_status",
                )
                cases = [
                    c for c in diff["case_diffs"] if status_filter == "All" or c["status"] == status_filter
                ]
                if cases:
                    st.dataframe(pd.DataFrame(cases), width="stretch", hide_index=True)

                    # Side-by-side output inspector
                    base_res_map = {r["case_id"]: r for r in repo.get_eval_results(base_id)}
                    cand_res_map = {r["case_id"]: r for r in repo.get_eval_results(cand_id)}
                    case_opts = {f"{c['case_id']} — {c['input_text'][:65]}": c["case_id"] for c in cases}
                    sel_case = case_opts[st.selectbox("Inspect Side-by-Side Outputs for Case", list(case_opts.keys()), key="cmp_sbs_case")]
                    sbs1, sbs2 = st.columns(2)
                    with sbs1:
                        st.markdown(f"**Baseline Output ({diff['baseline_run']['prompt_version']})**")
                        st.info((base_res_map.get(sel_case) or {}).get("actual_output", ""))
                    with sbs2:
                        st.markdown(f"**Candidate Output ({diff['candidate_run']['prompt_version']})**")
                        st.success((cand_res_map.get(sel_case) or {}).get("actual_output", ""))
                else:
                    st.info("No cases match the selected diff status.")

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Download Comparison Report (Markdown)",
                    data=generate_comparison_markdown_report(diff),
                    file_name=f"comparison_{base_id}_vs_{cand_id}.md",
                    mime="text/markdown",
                )
                dl2.download_button(
                    "Download Experiment History (CSV)",
                    data=eval_runs_to_csv(runs),
                    file_name="agentlens_experiments.csv",
                    mime="text/csv",
                )

    with tab_ab:
        st.subheader("Run Independent A/B Prompt or Multi-Model Experiment")
        st.caption(
            "Executes Configuration A and Configuration B independently across the selected benchmark slice and records both runs in the database."
        )
        datasets = repo.list_datasets()
        agents = repo.list_agents(include_external=False)
        prompts = repo.list_prompt_versions()
        if not datasets or not agents or not prompts:
            st.warning("Create at least one dataset, built-in agent, and prompt version first.")
        else:
            ds_map = {f"{d['name']} ({d['case_count']} cases)": d["id"] for d in datasets}
            ag_map = {a["name"]: a["id"] for a in agents}
            pv_map = {f"{p['agent_name']} — {p['version_tag']}: {p['name']}": p for p in prompts}

            sel_ds = ds_map[st.selectbox("Dataset", list(ds_map.keys()), key="ab_ds")]
            cases_all = repo.list_eval_cases(sel_ds)
            cats = ["All"] + sorted({c["category"] for c in cases_all})
            sel_cat = st.selectbox("Category Slice", cats, index=min(1, len(cats) - 1), key="ab_cat")

            col_a, col_b = st.columns(2)
            model_choices = ["demo-rag-reasoner"] + [m["model_id"] for m in NVIDIA_CURATED_MODELS]
            if settings.nvidia_model and settings.nvidia_model not in model_choices:
                model_choices.append(settings.nvidia_model)

            with col_a:
                st.markdown("#### Configuration A (Baseline)")
                ag_a = ag_map[st.selectbox("Agent A", list(ag_map.keys()), key="ab_ag_a")]
                pv_a = pv_map[st.selectbox("Prompt A", list(pv_map.keys()), index=0, key="ab_pv_a")]
                mod_a = st.selectbox("Model A", model_choices, index=0, key="ab_mod_a")
            with col_b:
                st.markdown("#### Configuration B (Candidate)")
                ag_b = ag_map[st.selectbox("Agent B", list(ag_map.keys()), key="ab_ag_b")]
                pv_b = pv_map[
                    st.selectbox("Prompt B", list(pv_map.keys()), index=min(1, len(pv_map) - 1), key="ab_pv_b")
                ]
                mod_b = st.selectbox(
                    "Model B",
                    model_choices,
                    index=1 if (not settings.demo_mode and settings.has_live_llm()) else 0,
                    key="ab_mod_b",
                )

            ab_metrics = st.multiselect(
                "Evaluation Metrics",
                AVAILABLE_METRIC_NAMES,
                default=CORE_METRIC_NAMES,
                key="ab_metrics",
            )

            if st.button("Execute Independent A/B Experiment", type="primary", key="ab_run_btn"):
                if not ab_metrics:
                    st.error("Select at least one metric.")
                else:
                    use_live_a = mod_a != "demo-rag-reasoner"
                    use_live_b = mod_b != "demo-rag-reasoner"
                    if (use_live_a or use_live_b) and (settings.demo_mode or not settings.has_live_llm()):
                        st.error("Selecting an NVIDIA model requires Live Mode with valid credentials in Settings.")
                    else:
                        prog = st.progress(0.0, text="Running Configuration A...")
                        run_a = run_dataset_evaluation(
                            repo=repo,
                            settings=settings,
                            run_name=f"A/B Base: {pv_a['version_tag']} ({mod_a})",
                            dataset_id=sel_ds,
                            agent_id=ag_a,
                            metric_names=ab_metrics,
                            category_filter=sel_cat,
                            prompt_version_override=pv_a["version_tag"],
                            system_prompt_override=pv_a["system_prompt"],
                            model_override=mod_a,
                            eval_mode="demo_local",
                            use_live_agent=use_live_a,
                        )
                        prog.progress(0.5, text="Running Configuration B...")
                        run_b = run_dataset_evaluation(
                            repo=repo,
                            settings=settings,
                            run_name=f"A/B Cand: {pv_b['version_tag']} ({mod_b})",
                            dataset_id=sel_ds,
                            agent_id=ag_b,
                            metric_names=ab_metrics,
                            category_filter=sel_cat,
                            prompt_version_override=pv_b["version_tag"],
                            system_prompt_override=pv_b["system_prompt"],
                            model_override=mod_b,
                            eval_mode="demo_local",
                            use_live_agent=use_live_b,
                        )
                        prog.progress(1.0, text="Done!")
                        prog.empty()
                        st.success(
                            f"Completed independent runs! Config A Pass: **{run_a['pass_rate']:.1%}** "
                            f"({run_a['avg_latency_ms']:.0f}ms) vs Config B Pass: **{run_b['pass_rate']:.1%}** "
                            f"({run_b['avg_latency_ms']:.0f}ms)."
                        )

    with tab_prompts:
        st.subheader("Prompt Versions & History")
        prompts = repo.list_prompt_versions()
        if prompts:
            st.dataframe(
                pd.DataFrame(prompts)[["agent_name", "version_tag", "name", "system_prompt", "notes", "created_at"]],
                width="stretch",
                hide_index=True,
            )

        with st.expander("Create or Edit Prompt Version", expanded=False):
            agents = repo.list_agents(include_external=False)
            if agents:
                ag_map = {a["name"]: a["id"] for a in agents}
                with st.form("pv_create_form"):
                    sel_ag = st.selectbox("Agent", list(ag_map.keys()))
                    ver_tag = st.text_input("Version Tag (e.g., v2.2)", value="v2.2")
                    pv_name = st.text_input("Prompt Title", value="Executive Precision Prompt")
                    sys_prompt = st.text_area(
                        "System Prompt",
                        value="Answer clearly, cite retrieved facts accurately, and avoid unverified claims.",
                        height=110,
                    )
                    notes = st.text_input("Change Notes", value="Created via Prompt Version Manager")
                    if st.form_submit_button("Save Prompt Version"):
                        if not ver_tag.strip() or not sys_prompt.strip():
                            st.error("Version tag and system prompt are required.")
                        else:
                            pid = repo.upsert_prompt_version(
                                name=pv_name.strip() or ver_tag.strip(),
                                agent_id=ag_map[sel_ag],
                                version_tag=ver_tag.strip(),
                                system_prompt=sys_prompt.strip(),
                                notes=notes.strip(),
                            )
                            st.success(f"Saved prompt version `{ver_tag}` (id `{pid}`).")
                            st.rerun()
