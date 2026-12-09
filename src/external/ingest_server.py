"""FastAPI HTTP ingestion server for external AI agents (runs embedded with Streamlit or standalone)."""

from __future__ import annotations

import os
import socket
import threading
from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException

from src.config import AppSettings
from src.db.database import init_db, resolve_db_target
from src.db.repository import AgentLensRepository
from src.external.auth import extract_bearer_token, verify_agent_credentials
from src.external.service import ExternalTraceRequest, ingest_external_execution


DEFAULT_INGEST_HOST = os.getenv("AGENTLENS_INGEST_HOST", "127.0.0.1")
DEFAULT_INGEST_PORT = int(os.getenv("AGENTLENS_INGEST_PORT", "8502"))

_SERVER_LOCK = threading.Lock()
_SERVER_THREAD: Optional[threading.Thread] = None


def create_ingest_app(
    db_path: Any = None,
    settings_provider: Optional[Any] = None,
) -> FastAPI:
    """Create the FastAPI ingestion application for external agents."""
    app = FastAPI(
        title="AgentLens AI External Agent Ingestion API",
        version="1.0.0",
    )

    def _get_repo() -> AgentLensRepository:
        target = resolve_db_target(db_path)
        init_db(target)
        return AgentLensRepository(target)

    def _get_settings() -> AppSettings:
        if settings_provider is not None:
            return settings_provider()
        target = resolve_db_target(db_path)
        s = AppSettings(db_path=target)
        repo = _get_repo()
        prefs = repo.load_app_settings()
        if prefs:
            s.apply_non_secret_dict(prefs)
        return s

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "service": "agentlens-external-ingest"}

    @app.post("/api/v1/agents/{agent_id}/ping")
    def ping_agent(
        agent_id: str,
        authorization: Optional[str] = Header(default=None),
        x_agentlens_key: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        repo = _get_repo()
        agent = repo.get_agent(agent_id)
        token = extract_bearer_token(authorization, x_agentlens_key)
        ok, code, msg = verify_agent_credentials(agent, token)
        if not ok:
            raise HTTPException(status_code=code, detail=msg)
        repo.record_external_ping(agent_id)
        updated = repo.get_agent(agent_id) or {}
        return {
            "ok": True,
            "agent_id": agent_id,
            "connection_status": updated.get("connection_status", "ping_ok"),
            "last_ping_at": updated.get("last_ping_at", ""),
            "last_seen_at": updated.get("last_seen_at", ""),
            "message": "Authentication verified. Send a real execution trace to mark status 'connected'.",
        }

    @app.get("/api/v1/agents/{agent_id}/status")
    def get_agent_status(
        agent_id: str,
        authorization: Optional[str] = Header(default=None),
        x_agentlens_key: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        repo = _get_repo()
        agent = repo.get_agent(agent_id)
        token = extract_bearer_token(authorization, x_agentlens_key)
        ok, code, msg = verify_agent_credentials(agent, token)
        if not ok:
            raise HTTPException(status_code=code, detail=msg)
        assert agent is not None
        return {
            "agent_id": agent_id,
            "name": agent["name"],
            "connection_status": agent.get("connection_status", "registered"),
            "last_ping_at": agent.get("last_ping_at", ""),
            "last_seen_at": agent.get("last_seen_at", ""),
            "last_trace_id": agent.get("last_trace_id", ""),
        }

    @app.post("/api/v1/traces")
    def ingest_trace(
        payload: ExternalTraceRequest,
        authorization: Optional[str] = Header(default=None),
        x_agentlens_key: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        repo = _get_repo()
        agent = repo.get_agent(payload.agent_id)
        token = extract_bearer_token(authorization, x_agentlens_key)
        ok, code, msg = verify_agent_credentials(agent, token)
        if not ok:
            raise HTTPException(status_code=code, detail=msg)
        settings = _get_settings()
        return ingest_external_execution(repo, settings, payload)

    return app


def is_ingest_server_listening(
    host: str = DEFAULT_INGEST_HOST, port: int = DEFAULT_INGEST_PORT
) -> bool:
    """Return True if the TCP port is already accepting connections."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def ensure_ingest_server_running(
    db_path: Any = None,
    host: str = DEFAULT_INGEST_HOST,
    port: int = DEFAULT_INGEST_PORT,
) -> str:
    """Start the embedded FastAPI ingestion server in a background daemon thread if not running."""
    global _SERVER_THREAD
    base_url = f"http://{host}:{port}"
    with _SERVER_LOCK:
        if is_ingest_server_listening(host, port):
            return base_url
        if _SERVER_THREAD is not None and _SERVER_THREAD.is_alive():
            return base_url

        app = create_ingest_app(db_path=db_path)
        config = uvicorn.Config(
            app=app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        _SERVER_THREAD = threading.Thread(
            target=server.run,
            name="agentlens-ingest-uvicorn",
            daemon=True,
        )
        _SERVER_THREAD.start()
    return base_url


if __name__ == "__main__":
    app = create_ingest_app()
    uvicorn.run(app, host=DEFAULT_INGEST_HOST, port=DEFAULT_INGEST_PORT)
