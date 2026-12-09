"""Tests for External Agent registration, Bearer auth, FastAPI ingestion, nested spans, DeepEval, and SDK."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.config import AppSettings
from src.db.database import init_db
from src.db.repository import AgentLensRepository
from src.external.auth import generate_agent_token, hash_token
from src.external.ingest_server import create_ingest_app
from src.external.sdk import AgentLensExternalClient
from src.observability.demo_agents import DEFAULT_AGENTS


def _setup_repo(tmp_path: Path) -> tuple[Path, AgentLensRepository, str, str]:
    db_file = tmp_path / "ext_test.db"
    init_db(db_file)
    repo = AgentLensRepository(db_file)
    ag0 = DEFAULT_AGENTS[0]
    repo.upsert_agent(
        ag0["id"], ag0["name"], ag0["description"], ag0["model"], ag0["prompt_version"], ag0["agent_type"]
    )
    raw_tok, tok_hash, tok_pref = generate_agent_token()
    repo.register_external_agent(
        agent_id="ext_order_bot",
        name="External Order Bot",
        description="External test agent",
        agent_type="tool_use",
        api_token_hash=tok_hash,
        token_prefix=tok_pref,
        model="custom-order-v1",
    )
    return db_file, repo, raw_tok, tok_hash


def test_external_agents_separated_from_builtin_and_auth_checks(tmp_path: Path) -> None:
    db_file, repo, raw_tok, _ = _setup_repo(tmp_path)

    # Register a second external agent
    raw_tok2, tok_hash2, tok_pref2 = generate_agent_token()
    repo.register_external_agent(
        agent_id="ext_billing_bot",
        name="External Billing Bot",
        description="Second external agent",
        agent_type="rag",
        api_token_hash=tok_hash2,
        token_prefix=tok_pref2,
    )

    builtin = repo.list_agents(include_external=False)
    external = repo.list_external_agents()
    assert len(builtin) == 1
    assert len(external) == 2
    assert all(a["api_token_hash"] != raw_tok for a in external)
    assert external[0]["connection_status"] == "registered"

    app = create_ingest_app(
        db_path=db_file,
        settings_provider=lambda: AppSettings(db_path=db_file, demo_mode=True),
    )
    client = TestClient(app)

    # Missing auth -> 401
    r_no_auth = client.post("/api/v1/agents/ext_order_bot/ping")
    assert r_no_auth.status_code == 401

    # Wrong token -> 403
    r_bad_auth = client.post(
        "/api/v1/agents/ext_order_bot/ping",
        headers={"Authorization": f"Bearer {raw_tok2}"},
    )
    assert r_bad_auth.status_code == 403

    # Unknown agent -> 404
    r_missing = client.post(
        "/api/v1/agents/does_not_exist/ping",
        headers={"Authorization": f"Bearer {raw_tok}"},
    )
    assert r_missing.status_code == 404

    # Valid ping -> ping_ok (NOT connected until genuine execution arrives)
    r_ok = client.post(
        "/api/v1/agents/ext_order_bot/ping",
        headers={"Authorization": f"Bearer {raw_tok}"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["connection_status"] == "ping_ok"


def test_http_ingestion_nested_spans_no_fake_tokens_and_deepeval(tmp_path: Path) -> None:
    db_file, repo, raw_tok, _ = _setup_repo(tmp_path)
    app = create_ingest_app(
        db_path=db_file,
        settings_provider=lambda: AppSettings(db_path=db_file, demo_mode=True),
    )
    client = TestClient(app)

    # Invalid payload -> 422
    bad_payload = client.post(
        "/api/v1/traces",
        headers={"Authorization": f"Bearer {raw_tok}"},
        json={"agent_id": "ext_order_bot", "input": "", "latency_ms": -5},
    )
    assert bad_payload.status_code == 422

    # Valid execution WITHOUT token counts -> must not fabricate tokens
    payload = {
        "agent_id": "ext_order_bot",
        "input": "Check order #1002 and refund rules.",
        "output": "Order #1002 is shipped. Unopened items qualify for a 14-day refund.",
        "status": "ok",
        "latency_ms": 220.5,
        "retrieval_context": [
            "Order #1002 is shipped.",
            "Unopened items qualify for a 14-day refund.",
        ],
        "spans": [
            {
                "id": "sp_root",
                "name": "agent_orchestrator",
                "span_type": "agent",
                "start_offset_ms": 0.0,
                "duration_ms": 215.0,
            },
            {
                "id": "sp_tool_1",
                "parent_span_id": "sp_root",
                "name": "order_api",
                "span_type": "tool",
                "input": {"order_id": "1002"},
                "output": {"status": "shipped"},
                "start_offset_ms": 10.0,
                "duration_ms": 80.0,
            },
        ],
        "run_evaluation": True,
        "eval_metrics": ["Faithfulness", "Answer Relevancy", "Latency SLA"],
    }
    res = client.post(
        "/api/v1/traces",
        headers={"Authorization": f"Bearer {raw_tok}"},
        json=payload,
    )
    assert res.status_code == 200
    body = res.json()
    assert body["usage_reported"] is False
    assert body["total_tokens"] == 0
    assert body["span_count"] == 2
    assert len(body["eval_results"]) == 3

    # Now agent status must be connected
    updated_ag = repo.get_agent("ext_order_bot")
    assert updated_ag is not None
    assert updated_ag["connection_status"] == "connected"
    assert updated_ag["last_trace_id"] == body["trace_id"]

    trace_detail = repo.get_trace_with_spans(body["trace_id"])
    assert trace_detail is not None
    assert trace_detail["environment"] == "external"
    assert trace_detail["spans"][1]["parent_span_id"] == "sp_root"

    saved_evals = repo.get_external_trace_evals(body["trace_id"])
    assert len(saved_evals) == 3


def test_python_sdk_context_manager_with_testclient(tmp_path: Path) -> None:
    db_file, repo, raw_tok, _ = _setup_repo(tmp_path)
    app = create_ingest_app(
        db_path=db_file,
        settings_provider=lambda: AppSettings(db_path=db_file, demo_mode=True),
    )
    tc = TestClient(app)

    # Route sdk httpx calls to FastAPI TestClient
    with patch("src.external.sdk.httpx.Client", return_value=tc):
        sdk = AgentLensExternalClient(
            base_url="http://testserver",
            agent_id="ext_order_bot",
            api_key=raw_tok,
        )
        with sdk.trace_execution(
            input_text="Hello external SDK",
            model="sdk-model-v1",
            retrieval_context=["AgentLens SDK supports nested tool calls."],
        ) as run:
            with run.step("planner", span_type="agent"):
                with run.tool_call("kb_tool", input_data={"q": "SDK"}) as t:
                    t.output = {"ok": True}
            run.set_output(
                "AgentLens SDK supports nested tool calls.",
                prompt_tokens=20,
                completion_tokens=10,
            )
    assert run.result is not None
    assert run.result["source"] == "external_sdk"
    assert run.result["total_tokens"] == 30
    assert run.result["span_count"] == 2
