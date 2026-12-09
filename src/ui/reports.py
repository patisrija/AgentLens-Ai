"""CSV, Markdown, and JSON report exporters for all 8 AgentLens AI report types (no secrets)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd


def traces_to_csv(traces: List[Dict[str, Any]]) -> str:
    """Export trace list to CSV string."""
    if not traces:
        return ""
    cols = [
        "id",
        "external_id",
        "started_at",
        "environment",
        "agent_name",
        "agent_model",
        "prompt_version",
        "status",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "total_cost_usd",
        "cost_verified",
        "langfuse_synced",
        "langfuse_trace_url",
        "source",
        "input_text",
        "output_text",
    ]
    df = pd.DataFrame(traces)
    available = [c for c in cols if c in df.columns]
    return df[available].to_csv(index=False)


def eval_results_to_csv(results: List[Dict[str, Any]]) -> str:
    """Export per-case DeepEval results to CSV string."""
    if not results:
        return ""
    cols = [
        "case_id",
        "category",
        "metric_name",
        "score",
        "threshold",
        "passed",
        "latency_ms",
        "cost_usd",
        "reason",
        "input_text",
        "expected_output",
        "actual_output",
    ]
    df = pd.DataFrame(results)
    available = [c for c in cols if c in df.columns]
    return df[available].to_csv(index=False)


def eval_runs_to_csv(runs: List[Dict[str, Any]]) -> str:
    """Export evaluation run history summary to CSV."""
    if not runs:
        return ""
    cols = [
        "id",
        "name",
        "agent_name",
        "dataset_name",
        "prompt_version",
        "eval_mode",
        "judge_model",
        "total_cases",
        "passed_cases",
        "pass_rate",
        "avg_score",
        "avg_latency_ms",
        "total_cost_usd",
        "created_at",
    ]
    df = pd.DataFrame(runs)
    available = [c for c in cols if c in df.columns]
    return df[available].to_csv(index=False)


def generate_eval_markdown_report(
    run: Dict[str, Any],
    metric_summary: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
) -> str:
    """Generate a comprehensive Markdown evaluation report."""
    lines: List[str] = [
        f"# AgentLens AI Evaluation Report: {run['name']}",
        "",
        f"- **Run ID:** `{run['id']}`",
        f"- **Agent:** {run.get('agent_name', run['agent_id'])} (Prompt `{run['prompt_version']}`)",
        f"- **Dataset:** {run.get('dataset_name', run['dataset_id'])} ({run['total_cases']} cases)",
        f"- **Eval Mode:** `{run['eval_mode']}` | **Judge:** `{run['judge_model']}`",
        f"- **Overall Pass Rate:** **{run['pass_rate']:.1%}** ({run['passed_cases']}/{run['total_cases']} cases passed all metrics)",
        f"- **Average Score:** **{run['avg_score']:.3f}**",
        f"- **Average Latency:** {run['avg_latency_ms']:.1f} ms | **Verified Cost:** ${run['total_cost_usd']:.6f}",
        f"- **Timestamp (UTC):** {run['created_at']}",
        "",
        "## Metric Breakdown",
        "",
        "| Metric | Avg Score | Pass Rate | Min | Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in metric_summary:
        lines.append(
            f"| {m['metric_name']} | {m['avg_score']:.3f} | {m['pass_rate']:.1%} | "
            f"{m['min_score']:.3f} | {m['max_score']:.3f} |"
        )

    failed = [r for r in results if not r["passed"]]
    lines.extend(["", f"## Failed Metric Checks ({len(failed)})", ""])
    if not failed:
        lines.append("All metric checks passed across every case in this run.")
    else:
        for f in failed[:25]:
            lines.append(
                f"- **`{f['case_id']}` ({f['category']}) — {f['metric_name']}** "
                f"(score `{f['score']:.3f}` < `{f['threshold']:.2f}`): {f['reason']}"
            )
    return "\n".join(lines)


def generate_comparison_markdown_report(diff: Dict[str, Any]) -> str:
    """Generate a Markdown regression comparison report between two evaluation runs."""
    base = diff["baseline_run"]
    cand = diff["candidate_run"]
    lines: List[str] = [
        "# AgentLens AI Regression Comparison Report",
        "",
        f"- **Baseline:** {base['name']} (`{base['prompt_version']}` | Pass Rate `{base['pass_rate']:.1%}` | Avg `{base['avg_score']:.3f}`)",
        f"- **Candidate:** {cand['name']} (`{cand['prompt_version']}` | Pass Rate `{cand['pass_rate']:.1%}` | Avg `{cand['avg_score']:.3f}`)",
        f"- **Net Pass-Rate Delta:** {diff['pass_rate_delta']:+.1%}",
        f"- **Net Score Delta:** {diff['avg_score_delta']:+.3f}",
        f"- **Latency Delta:** {diff['latency_delta_ms']:+.1f} ms",
        f"- **Regressed Cases:** {diff['regressions']} | **Improved Cases:** {diff['improvements']}",
        "",
        "## Metric Deltas",
        "",
        "| Metric | Baseline Score | Candidate Score | Delta | Pass Rate Delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in diff["metric_diffs"]:
        lines.append(
            f"| {m['metric_name']} | {m['baseline_score']:.3f} | {m['candidate_score']:.3f} | "
            f"{m['score_delta']:+.3f} | {m['pass_rate_delta']:+.1%} |"
        )

    regressed_cases = [c for c in diff["case_diffs"] if c["status"] == "Regressed"]
    lines.extend(["", f"## Regressed Cases ({len(regressed_cases)})", ""])
    if not regressed_cases:
        lines.append("No case-level pass-to-fail regressions detected.")
    else:
        for c in regressed_cases:
            lines.append(
                f"- `{c['case_id']}` ({c['category']}): {c['baseline_avg']:.3f} -> {c['candidate_avg']:.3f} ({c['input_text'][:80]})"
            )
    return "\n".join(lines)


def build_report_bundle(
    report_type: str,
    *,
    agents: List[Dict[str, Any]],
    traces: List[Dict[str, Any]],
    runs: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    metric_summary: List[Dict[str, Any]],
    diff: Dict[str, Any] | None = None,
) -> Dict[str, str]:
    """Generate CSV, Markdown, and JSON strings for any of the 8 supported report types."""
    if report_type == "Agent Performance Report":
        df = pd.DataFrame(agents) if agents else pd.DataFrame()
        csv_s = df.to_csv(index=False) if not df.empty else ""
        md_lines = ["# Agent Performance Report", ""]
        for a in agents:
            tc = int(a.get("trace_count", 0))
            ec = int(a.get("error_count", 0))
            sr = ((tc - ec) / tc * 100.0) if tc else 0.0
            md_lines.append(
                f"- **{a['name']}** (`{a['agent_type']}`, `{'External' if a.get('is_external') else 'Built-in'}`): "
                f"{tc} traces, {sr:.1f}% success, avg {a.get('avg_latency_ms', 0.0):.1f} ms, {a.get('total_tokens', 0)} tokens"
            )
        json_s = json.dumps({"report_type": report_type, "agents": agents}, indent=2, default=str)
        return {"csv": csv_s, "markdown": "\n".join(md_lines), "json": json_s}

    if report_type in {"Evaluation Report", "Benchmark Report"} and runs:
        run = runs[0]
        csv_s = eval_results_to_csv(results)
        md_s = generate_eval_markdown_report(run, metric_summary, results)
        json_s = json.dumps(
            {"report_type": report_type, "run": run, "metric_summary": metric_summary, "results": results},
            indent=2,
            default=str,
        )
        return {"csv": csv_s, "markdown": md_s, "json": json_s}

    if report_type in {"Prompt Comparison Report", "Model Comparison Report"} and diff and "error" not in diff:
        df = pd.DataFrame(diff.get("metric_diffs", []))
        csv_s = df.to_csv(index=False) if not df.empty else ""
        md_s = generate_comparison_markdown_report(diff)
        json_s = json.dumps({"report_type": report_type, "comparison": diff}, indent=2, default=str)
        return {"csv": csv_s, "markdown": md_s, "json": json_s}

    if report_type == "Error Analysis Report":
        err_traces = [t for t in traces if t.get("status") == "error"]
        csv_s = traces_to_csv(err_traces)
        md_lines = [f"# Error Analysis Report ({len(err_traces)} Failed Executions)", ""]
        if not err_traces:
            md_lines.append("No failed executions recorded in the active workspace.")
        for t in err_traces:
            md_lines.append(
                f"- `{t['id']}` ({t.get('agent_name')}, {t.get('started_at')}): {t.get('output_text', '')[:160]}"
            )
        json_s = json.dumps({"report_type": report_type, "errors": err_traces}, indent=2, default=str)
        return {"csv": csv_s, "markdown": "\n".join(md_lines), "json": json_s}

    if report_type == "Token Usage Report":
        df = pd.DataFrame(traces)
        grouped = (
            df.groupby(["agent_name", "agent_model"], as_index=False)
            .agg(
                executions=("id", "count"),
                prompt_tokens=("prompt_tokens", "sum"),
                completion_tokens=("completion_tokens", "sum"),
                total_tokens=("total_tokens", "sum"),
            )
            if not df.empty
            else pd.DataFrame()
        )
        csv_s = grouped.to_csv(index=False) if not grouped.empty else ""
        md_lines = ["# Token Usage Report", ""]
        for _, r in grouped.iterrows():
            md_lines.append(
                f"- **{r['agent_name']}** (`{r['agent_model']}`): {int(r['executions'])} runs, "
                f"{int(r['prompt_tokens']):,} prompt + {int(r['completion_tokens']):,} completion = "
                f"{int(r['total_tokens']):,} total tokens"
            )
        json_s = json.dumps(
            {"report_type": report_type, "summary": grouped.to_dict(orient="records") if not grouped.empty else []},
            indent=2,
            default=str,
        )
        return {"csv": csv_s, "markdown": "\n".join(md_lines), "json": json_s}

    # Default: Trace Report
    csv_s = traces_to_csv(traces)
    md_lines = [f"# Trace Report ({len(traces)} Executions)", ""]
    for t in traces[:50]:
        md_lines.append(
            f"- `{t['id']}` [{t.get('environment')}] {t.get('agent_name')} — `{t.get('status')}`, "
            f"{t.get('latency_ms', 0.0):.1f} ms, {t.get('total_tokens', 0)} tokens"
        )
    json_s = json.dumps({"report_type": report_type, "traces": traces}, indent=2, default=str)
    return {"csv": csv_s, "markdown": "\n".join(md_lines), "json": json_s}
