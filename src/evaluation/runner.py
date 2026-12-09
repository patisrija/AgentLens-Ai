"""Batch evaluation runner with concurrent execution for fast Live NVIDIA & DeepEval judging."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import AppSettings
from src.db.repository import AgentLensRepository, new_id, utc_now_iso
from src.evaluation.metrics import CORE_METRIC_NAMES, evaluate_single_trace
from src.evaluation.regression import check_and_record_run_alerts
from src.observability.demo_agents import run_demo_agent, run_live_agent
from src.observability.langfuse_client import LangfuseAdapter
from src.observability.tracer import AgentTracer


def _evaluate_one_case(
    *,
    idx: int,
    case: Dict[str, Any],
    repo: AgentLensRepository,
    settings: AppSettings,
    agent: Dict[str, Any],
    run_id: str,
    prompt_ver: str,
    system_prompt_override: Optional[str],
    model_override: Optional[str],
    selected_metrics: List[str],
    eval_mode: str,
    use_live_agent: bool,
    simulate_hallucination_rate: float,
    push_to_langfuse: bool,
) -> Tuple[int, bool, float, float, List[Dict[str, Any]], str]:
    tracer = AgentTracer(repo, settings)
    sim_halluc = (
        simulate_hallucination_rate > 0
        and (idx % max(1, int(round(1.0 / simulate_hallucination_rate))) == 0)
    )

    if use_live_agent:
        exec_res = run_live_agent(
            tracer=tracer,
            settings=settings,
            agent=agent,
            query=case["input_text"],
            model_override=model_override,
            system_prompt_override=system_prompt_override,
            prompt_version_tag=prompt_ver,
            stream=False,
            session_id=f"eval_{run_id}",
        )
    else:
        exec_res = run_demo_agent(
            tracer=tracer,
            agent=agent,
            query=case["input_text"],
            prompt_version_override=prompt_ver,
            simulate_hallucination=sim_halluc,
            source="eval_run",
            session_id=f"eval_{run_id}",
        )

    case_scores, judge_label = evaluate_single_trace(
        input_text=case["input_text"],
        actual_output=exec_res.output_text,
        expected_output=case["expected_output"],
        retrieval_context=exec_res.retrieval_context,
        latency_ms=exec_res.latency_ms,
        metric_names=selected_metrics,
        settings=settings,
        eval_mode=eval_mode,
    )

    case_passed = all(s["passed"] for s in case_scores)
    ext_trace_id = exec_res.langfuse_trace_id
    cost = exec_res.total_cost_usd if exec_res.cost_verified else 0.0

    rows: List[Dict[str, Any]] = []
    for s in case_scores:
        rows.append(
            {
                "id": new_id("res"),
                "run_id": run_id,
                "case_id": case["id"],
                "trace_id": exec_res.trace_id,
                "metric_name": s["metric_name"],
                "score": s["score"],
                "threshold": s["threshold"],
                "passed": s["passed"],
                "reason": s["reason"],
                "actual_output": exec_res.output_text,
                "latency_ms": exec_res.latency_ms,
                "cost_usd": cost,
                "created_at": utc_now_iso(),
            }
        )
        if push_to_langfuse and ext_trace_id and settings.has_langfuse():
            langfuse = LangfuseAdapter(settings)
            langfuse.push_score(
                trace_id=ext_trace_id,
                name=s["metric_name"],
                value=s["score"],
                comment=s["reason"],
            )

    return idx, case_passed, exec_res.latency_ms, cost, rows, judge_label


def run_dataset_evaluation(
    repo: AgentLensRepository,
    settings: AppSettings,
    run_name: str,
    dataset_id: str,
    agent_id: str,
    metric_names: Optional[List[str]] = None,
    category_filter: Optional[str] = None,
    prompt_version_override: Optional[str] = None,
    system_prompt_override: Optional[str] = None,
    model_override: Optional[str] = None,
    eval_mode: str = "demo_local",
    use_live_agent: bool = False,
    simulate_hallucination_rate: float = 0.0,
    push_to_langfuse: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Execute an agent across all selected dataset cases, score with DeepEval, and persist results."""
    agent = repo.get_agent(agent_id)
    if not agent:
        raise ValueError(f"Agent '{agent_id}' not found.")

    cases = repo.list_eval_cases(dataset_id, category=category_filter)
    if not cases:
        raise ValueError("No evaluation cases matched the selected dataset/category.")

    selected_metrics = metric_names or CORE_METRIC_NAMES
    run_id = new_id("run")
    prompt_ver = prompt_version_override or agent["prompt_version"]

    all_results: List[Dict[str, Any]] = []
    passed_cases_count = 0
    latencies: List[float] = []
    total_cost = 0.0
    judge_label = "deterministic-deepeval-v1"
    total = len(cases)

    use_parallel = (eval_mode == "deepeval_llm" or use_live_agent) and total > 1
    if use_parallel:
        completed_count = 0
        with ThreadPoolExecutor(max_workers=min(5, total)) as pool:
            futures = {
                pool.submit(
                    _evaluate_one_case,
                    idx=idx,
                    case=case,
                    repo=repo,
                    settings=settings,
                    agent=agent,
                    run_id=run_id,
                    prompt_ver=prompt_ver,
                    system_prompt_override=system_prompt_override,
                    model_override=model_override,
                    selected_metrics=selected_metrics,
                    eval_mode=eval_mode,
                    use_live_agent=use_live_agent,
                    simulate_hallucination_rate=simulate_hallucination_rate,
                    push_to_langfuse=push_to_langfuse,
                ): case
                for idx, case in enumerate(cases, start=1)
            }
            for fut in as_completed(futures):
                case = futures[fut]
                _, case_passed, lat_ms, cost, rows, judge_label = fut.result()
                completed_count += 1
                if progress_callback:
                    progress_callback(
                        completed_count,
                        total,
                        f"Completed {case['category']}: {case['input_text'][:45]}...",
                    )
                if case_passed:
                    passed_cases_count += 1
                latencies.append(lat_ms)
                total_cost += cost
                all_results.extend(rows)
    else:
        for idx, case in enumerate(cases, start=1):
            if progress_callback:
                progress_callback(idx, total, f"Evaluating {case['category']}: {case['input_text'][:48]}...")
            _, case_passed, lat_ms, cost, rows, judge_label = _evaluate_one_case(
                idx=idx,
                case=case,
                repo=repo,
                settings=settings,
                agent=agent,
                run_id=run_id,
                prompt_ver=prompt_ver,
                system_prompt_override=system_prompt_override,
                model_override=model_override,
                selected_metrics=selected_metrics,
                eval_mode=eval_mode,
                use_live_agent=use_live_agent,
                simulate_hallucination_rate=simulate_hallucination_rate,
                push_to_langfuse=push_to_langfuse,
            )
            if case_passed:
                passed_cases_count += 1
            latencies.append(lat_ms)
            total_cost += cost
            all_results.extend(rows)

    avg_score = sum(r["score"] for r in all_results) / max(1, len(all_results))
    pass_rate = passed_cases_count / max(1, total)
    avg_latency = sum(latencies) / max(1, len(latencies))

    run_record = {
        "id": run_id,
        "name": run_name,
        "dataset_id": dataset_id,
        "agent_id": agent_id,
        "prompt_version": prompt_ver,
        "eval_mode": eval_mode,
        "judge_model": judge_label,
        "status": "completed",
        "total_cases": total,
        "passed_cases": passed_cases_count,
        "avg_score": round(avg_score, 4),
        "pass_rate": round(pass_rate, 4),
        "avg_latency_ms": round(avg_latency, 2),
        "total_cost_usd": round(total_cost, 6),
        "created_at": utc_now_iso(),
    }
    repo.save_eval_run(run_record, all_results)
    check_and_record_run_alerts(
        repo=repo,
        run_id=run_id,
        run_name=run_name,
        pass_rate=pass_rate,
        avg_latency_ms=avg_latency,
        total_cost_usd=total_cost,
        sla=settings.sla,
    )
    return run_record
