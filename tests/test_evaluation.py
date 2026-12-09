"""Tests for genuine DeepEval BaseMetric scoring, batch evaluation, and run comparison."""

from __future__ import annotations

from pathlib import Path

from src.config import AppSettings
from src.db.repository import AgentLensRepository
from src.db.seed_demo import seed_demo_database
from src.evaluation.metrics import AVAILABLE_METRIC_NAMES, evaluate_single_trace
from src.evaluation.regression import compare_eval_runs
from src.evaluation.runner import run_dataset_evaluation
from src.ui.reports import build_report_bundle, eval_results_to_csv, generate_eval_markdown_report


def test_all_ten_evaluation_metrics_and_reports(tmp_path: Path) -> None:
    settings = AppSettings(db_path=tmp_path / "m10.db", demo_mode=True)
    context = [
        "Annual Pro subscriptions qualify for a full refund within 14 calendar days if usage is under 500,000 tokens."
    ]
    scores, judge = evaluate_single_trace(
        input_text="What is the Annual Pro refund policy?",
        actual_output="Annual Pro subscriptions qualify for a full refund within 14 calendar days if usage is under 500,000 tokens.",
        expected_output="Annual Pro subscriptions qualify for a full refund within 14 calendar days if usage is under 500,000 tokens.",
        retrieval_context=context,
        latency_ms=250.0,
        metric_names=AVAILABLE_METRIC_NAMES,
        settings=settings,
    )
    assert len(scores) == 10
    assert all(s["passed"] for s in scores)

    bundle = build_report_bundle(
        "Agent Performance Report",
        agents=[{"name": "Demo", "agent_type": "rag", "is_external": 0, "trace_count": 1, "error_count": 0}],
        traces=[],
        runs=[],
        results=[],
        metric_summary=[],
    )
    assert "Agent Performance Report" in bundle["markdown"]
    assert "Demo" in bundle["csv"]


def test_deterministic_metrics_distinguish_grounded_vs_hallucinated(tmp_path: Path) -> None:
    settings = AppSettings(db_path=tmp_path / "m.db", demo_mode=True)
    context = [
        "Annual Pro subscriptions qualify for a full refund within 14 calendar days if usage is under 500,000 tokens."
    ]

    grounded, _ = evaluate_single_trace(
        input_text="What is the Annual Pro refund policy?",
        actual_output="Annual Pro subscriptions qualify for a full refund within 14 calendar days if usage is under 500,000 tokens.",
        expected_output="Annual Pro subscriptions qualify for a full refund within 14 calendar days under 500,000 tokens.",
        retrieval_context=context,
        latency_ms=250.0,
        metric_names=["Faithfulness", "Answer Relevancy", "Hallucination Safety", "Latency SLA"],
        settings=settings,
    )
    hallucinated, _ = evaluate_single_trace(
        input_text="What is the Annual Pro refund policy?",
        actual_output="AgentLens gives an unlimited 90-day refund on all monthly plans and 100% free GPU credits.",
        expected_output="Annual Pro subscriptions qualify for a full refund within 14 calendar days under 500,000 tokens.",
        retrieval_context=context,
        latency_ms=12000.0,
        metric_names=["Faithfulness", "Answer Relevancy", "Hallucination Safety", "Latency SLA"],
        settings=settings,
    )

    g_map = {m["metric_name"]: m["score"] for m in grounded}
    h_map = {m["metric_name"]: m["score"] for m in hallucinated}

    assert g_map["Faithfulness"] > h_map["Faithfulness"]
    assert g_map["Answer Relevancy"] > h_map["Answer Relevancy"]
    assert g_map["Hallucination Safety"] > h_map["Hallucination Safety"]
    assert g_map["Latency SLA"] == 1.0
    assert h_map["Latency SLA"] == 0.0


def test_batch_eval_comparison_and_reports(tmp_path: Path) -> None:
    db_file = tmp_path / "eval_test.db"
    seed_demo_database(db_file)
    repo = AgentLensRepository(db_file)
    settings = AppSettings(db_path=db_file, demo_mode=True)

    runs = repo.list_eval_runs()
    assert len(runs) == 2

    ds_id = repo.list_datasets()[0]["id"]
    new_run = run_dataset_evaluation(
        repo=repo,
        settings=settings,
        run_name="Instruction Following Focus Run",
        dataset_id=ds_id,
        agent_id="agent_sql_analyst",
        category_filter="Instruction Following",
        eval_mode="demo_local",
    )
    assert new_run["total_cases"] == 5

    v1 = next(r for r in runs if r["prompt_version"] == "v1.0")
    v2 = next(r for r in runs if r["prompt_version"] == "v2.1")
    diff = compare_eval_runs(repo, v1["id"], v2["id"])
    assert diff["candidate_run"]["avg_score"] >= diff["baseline_run"]["avg_score"]

    summary = repo.get_run_metric_summary(v2["id"])
    results = repo.get_eval_results(v2["id"])
    md = generate_eval_markdown_report(v2, summary, results)
    csv_out = eval_results_to_csv(results)
    assert "AgentLens AI Evaluation Report" in md
    assert "case_id,category,metric_name" in csv_out
