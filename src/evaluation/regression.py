"""Regression analysis and automated SLA alert detection."""

from __future__ import annotations

from typing import Any, Dict, List

from src.config import SLAThresholds
from src.db.repository import AgentLensRepository


def compare_eval_runs(
    repo: AgentLensRepository,
    baseline_run_id: str,
    candidate_run_id: str,
) -> Dict[str, Any]:
    """Compare two evaluation runs across aggregate metrics and individual cases."""
    runs = {r["id"]: r for r in repo.list_eval_runs()}
    base_run = runs.get(baseline_run_id)
    cand_run = runs.get(candidate_run_id)
    if not base_run or not cand_run:
        return {"error": "Selected evaluation runs were not found."}

    base_metrics = {m["metric_name"]: m for m in repo.get_run_metric_summary(baseline_run_id)}
    cand_metrics = {m["metric_name"]: m for m in repo.get_run_metric_summary(candidate_run_id)}

    all_metric_names = sorted(set(base_metrics.keys()) | set(cand_metrics.keys()))
    metric_diffs: List[Dict[str, Any]] = []
    for m in all_metric_names:
        b = base_metrics.get(m, {})
        c = cand_metrics.get(m, {})
        b_score = float(b.get("avg_score", 0.0))
        c_score = float(c.get("avg_score", 0.0))
        b_pass = float(b.get("pass_rate", 0.0))
        c_pass = float(c.get("pass_rate", 0.0))
        metric_diffs.append(
            {
                "metric_name": m,
                "baseline_score": round(b_score, 4),
                "candidate_score": round(c_score, 4),
                "score_delta": round(c_score - b_score, 4),
                "baseline_pass_rate": round(b_pass, 4),
                "candidate_pass_rate": round(c_pass, 4),
                "pass_rate_delta": round(c_pass - b_pass, 4),
            }
        )

    # Case-level pass/fail comparison
    base_results = repo.get_eval_results(baseline_run_id)
    cand_results = repo.get_eval_results(candidate_run_id)

    def _group_by_case(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        grouped: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            cid = r["case_id"]
            if cid not in grouped:
                grouped[cid] = {
                    "case_id": cid,
                    "category": r["category"],
                    "input_text": r["input_text"],
                    "scores": [],
                    "all_passed": True,
                    "actual_output": r["actual_output"],
                }
            grouped[cid]["scores"].append(float(r["score"]))
            if not r["passed"]:
                grouped[cid]["all_passed"] = False
        for g in grouped.values():
            g["avg_score"] = sum(g["scores"]) / max(1, len(g["scores"]))
        return grouped

    b_cases = _group_by_case(base_results)
    c_cases = _group_by_case(cand_results)

    case_diffs: List[Dict[str, Any]] = []
    regressions = 0
    improvements = 0
    for cid in sorted(set(b_cases.keys()) & set(c_cases.keys())):
        bc = b_cases[cid]
        cc = c_cases[cid]
        if bc["all_passed"] and not cc["all_passed"]:
            status = "Regressed"
            regressions += 1
        elif not bc["all_passed"] and cc["all_passed"]:
            status = "Improved"
            improvements += 1
        elif cc["avg_score"] - bc["avg_score"] < -0.05:
            status = "Score Drop"
        elif cc["avg_score"] - bc["avg_score"] > 0.05:
            status = "Score Gain"
        else:
            status = "Unchanged"
        case_diffs.append(
            {
                "case_id": cid,
                "category": bc["category"],
                "input_text": bc["input_text"],
                "baseline_avg": round(bc["avg_score"], 3),
                "candidate_avg": round(cc["avg_score"], 3),
                "delta": round(cc["avg_score"] - bc["avg_score"], 3),
                "baseline_passed": bc["all_passed"],
                "candidate_passed": cc["all_passed"],
                "status": status,
            }
        )

    return {
        "baseline_run": base_run,
        "candidate_run": cand_run,
        "metric_diffs": metric_diffs,
        "case_diffs": case_diffs,
        "regressions": regressions,
        "improvements": improvements,
        "avg_score_delta": round(float(cand_run["avg_score"]) - float(base_run["avg_score"]), 4),
        "pass_rate_delta": round(float(cand_run["pass_rate"]) - float(base_run["pass_rate"]), 4),
        "latency_delta_ms": round(
            float(cand_run["avg_latency_ms"]) - float(base_run["avg_latency_ms"]), 2
        ),
        "cost_delta_usd": round(
            float(cand_run["total_cost_usd"]) - float(base_run["total_cost_usd"]), 6
        ),
    }


def check_and_record_run_alerts(
    repo: AgentLensRepository,
    run_id: str,
    run_name: str,
    pass_rate: float,
    avg_latency_ms: float,
    total_cost_usd: float,
    sla: SLAThresholds,
) -> List[str]:
    """Emit persistent alerts in SQLite if an evaluation run breaches SLA thresholds."""
    created: List[str] = []
    if pass_rate < 0.75:
        created.append(
            repo.create_alert(
                severity="critical" if pass_rate < 0.60 else "warning",
                category="eval_pass_rate",
                message=f"Eval run '{run_name}' pass rate dropped to {pass_rate:.1%} (below 75.0% target).",
                run_id=run_id,
            )
        )
    if avg_latency_ms > sla.max_latency_ms:
        created.append(
            repo.create_alert(
                severity="warning",
                category="latency_sla",
                message=f"Eval run '{run_name}' average latency {avg_latency_ms:.0f}ms exceeded SLA {sla.max_latency_ms:.0f}ms.",
                run_id=run_id,
            )
        )
    if total_cost_usd > sla.max_cost_usd * 25:
        created.append(
            repo.create_alert(
                severity="info",
                category="cost_budget",
                message=f"Eval run '{run_name}' cumulative cost (${total_cost_usd:.4f}) exceeded batch budget.",
                run_id=run_id,
            )
        )
    return created
