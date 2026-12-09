"""Tests for SQLite schema, safe migrations, persistent settings, and 5-category benchmark seeding."""

from __future__ import annotations

from pathlib import Path

from src.db.database import init_db
from src.db.repository import AgentLensRepository
from src.db.seed_demo import seed_demo_database


def test_seed_demo_database_and_categories(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agentlens.db"
    seeded = seed_demo_database(db_file)
    assert seeded is True

    seeded_again = seed_demo_database(db_file)
    assert seeded_again is False

    repo = AgentLensRepository(db_file)
    agents = repo.list_agents()
    assert len(agents) == 3

    datasets = repo.list_datasets()
    assert len(datasets) == 1
    assert datasets[0]["case_count"] == 26

    cases = repo.list_eval_cases(datasets[0]["id"])
    categories = {c["category"] for c in cases}
    assert categories == {
        "General Question Answering",
        "RAG & Context Relevance",
        "Hallucination Detection",
        "Instruction Following",
        "Safety & Reliability",
    }

    prompts = repo.list_prompt_versions()
    assert len(prompts) >= 3

    configs = repo.list_model_configs()
    assert len(configs) >= 2

    kpis = repo.get_kpis()
    assert kpis["total_traces"] >= 24
    assert kpis["total_runs"] == 2


def test_app_settings_persistence_across_restarts(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"
    init_db(db_file)
    repo1 = AgentLensRepository(db_file)
    repo1.save_app_settings({"demo_mode": False, "nvidia_model": "nvidia/nemotron-3.5-super-vl-120b-a12b"})

    repo2 = AgentLensRepository(db_file)
    loaded = repo2.load_app_settings()
    assert loaded["demo_mode"] is False
    assert loaded["nvidia_model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
