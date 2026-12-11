"""Configuration, model registry, pricing, and runtime settings for AgentLens AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "agentlens.db"

_ENV_PATH = BASE_DIR / ".env"
load_dotenv(_ENV_PATH, override=False)
_DOTENV_MTIME: Optional[float] = _ENV_PATH.stat().st_mtime if _ENV_PATH.exists() else None


def _refresh_dotenv_if_changed() -> None:
    """Reload .env only when its file modification timestamp changes on disk."""
    global _DOTENV_MTIME
    try:
        if _ENV_PATH.exists():
            cur_mtime = _ENV_PATH.stat().st_mtime
            if _DOTENV_MTIME is None or cur_mtime > _DOTENV_MTIME:
                load_dotenv(_ENV_PATH, override=True)
                _DOTENV_MTIME = cur_mtime
    except Exception:
        pass


def sanitize_secret(value: Optional[str]) -> str:
    """Trim whitespace, accidental wrapping quotes, and Bearer prefixes from an API key."""
    s = str(value or "").strip()
    while len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if s.lower().startswith("bearer "):
        s = s[7:].strip()
    return s


def _get_secret(key: str, default: str = "") -> str:
    """Read configuration from Streamlit st.secrets first (authoritative on Cloud), then .env/environment."""
    _refresh_dotenv_if_changed()
    try:
        import streamlit as st

        if key in st.secrets:
            val = sanitize_secret(st.secrets[key])
            if val:
                return val
        for sec_val in st.secrets.values():
            if isinstance(sec_val, dict) or hasattr(sec_val, "get"):
                nested = sec_val.get(key)  # type: ignore[union-attr]
                cleaned = sanitize_secret(nested)
                if cleaned:
                    return cleaned
    except Exception:
        pass
    env_val = sanitize_secret(os.getenv(key))
    if env_val:
        return env_val
    return default


def get_database_url() -> str:
    """Return normalized PostgreSQL DATABASE_URL from environment (.env) or Streamlit secrets."""
    raw = _get_secret("DATABASE_URL", "")
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    return raw


def is_postgres_url(value: Any) -> bool:
    """Return True when value looks like a PostgreSQL connection URI."""
    s = str(value or "").strip().lower()
    return s.startswith("postgresql://") or s.startswith("postgres://")
NVIDIA_DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

NVIDIA_CURATED_MODELS: List[Dict[str, str]] = [
    {
        "label": "Nemotron 3.5 Super VL 120B (Verified Default)",
        "model_id": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    },
    {
        "label": "Llama 3.1 70B Instruct",
        "model_id": "meta/llama-3.1-70b-instruct",
    },
    {
        "label": "Llama 3.3 70B Instruct",
        "model_id": "meta/llama-3.3-70b-instruct",
    },
    {
        "label": "Llama 3.1 Nemotron 70B Instruct",
        "model_id": "nvidia/llama-3.1-nemotron-70b-instruct",
    },
]

# Verified USD pricing per 1M tokens (input, output).
# Models absent from this table report cost_verified=False (N/A) rather than guessing.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "demo-rag-reasoner": (0.15, 0.60),
    "demo-sql-analyst": (0.20, 0.80),
    "demo-code-triage": (0.25, 1.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama3.1": (0.0, 0.0),
}


def mask_secret(value: str) -> str:
    """Return a strictly non-revealing status string without exposing any characters of an API key."""
    s = (value or "").strip()
    return "Configured (Hidden)" if s else "Not Set"


@dataclass
class SLAThresholds:
    """Evaluation and observability SLA thresholds."""

    min_faithfulness: float = 0.70
    min_answer_relevancy: float = 0.70
    min_context_precision: float = 0.65
    max_hallucination_risk: float = 0.30
    max_latency_ms: float = 5000.0
    max_cost_usd: float = 0.05


@dataclass
class GenerationParams:
    """Configurable LLM inference parameters for Live Mode."""

    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 1024
    reasoning_effort: str = "low"
    stream: bool = True
    timeout_sec: float = 60.0


@dataclass
class AppSettings:
    """Runtime application settings supporting Demo Mode and Live Mode."""

    database_url: str = field(default_factory=get_database_url)
    db_path: Any = None
    demo_mode: bool = True
    theme_mode: str = "dark"

    def __post_init__(self) -> None:
        if self.db_path is None:
            self.db_path = self.database_url or None

    def resolve_db_target(self) -> Any:
        """Return explicit test Path if provided, otherwise read live DATABASE_URL cleanly."""
        if isinstance(self.db_path, Path):
            return self.db_path
        live_url = get_database_url()
        if live_url:
            return live_url
        if self.db_path not in (None, ""):
            return self.db_path
        return self.database_url

    def has_database(self) -> bool:
        """Return True when a PostgreSQL DATABASE_URL is configured."""
        return is_postgres_url(self.resolve_db_target())

    # Live LLM provider configuration (OpenAI-compatible)
    llm_provider: str = field(
        default_factory=lambda: _get_secret("AGENTLENS_LLM_PROVIDER", "nvidia")
    )
    nvidia_api_key: str = field(default_factory=lambda: _get_secret("NVIDIA_API_KEY", ""))
    nvidia_base_url: str = field(
        default_factory=lambda: _get_secret("NVIDIA_BASE_URL", NVIDIA_DEFAULT_BASE_URL)
        or NVIDIA_DEFAULT_BASE_URL
    )
    nvidia_model: str = field(
        default_factory=lambda: _get_secret("NVIDIA_MODEL", NVIDIA_DEFAULT_MODEL)
        or NVIDIA_DEFAULT_MODEL
    )

    openai_api_key: str = field(default_factory=lambda: _get_secret("OPENAI_API_KEY", ""))
    openai_base_url: str = field(
        default_factory=lambda: _get_secret("OPENAI_BASE_URL", "https://api.openai.com/v1")
        or "https://api.openai.com/v1"
    )
    openai_model: str = field(
        default_factory=lambda: _get_secret("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini"
    )

    ollama_base_url: str = field(
        default_factory=lambda: _get_secret("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        or "http://localhost:11434/v1"
    )
    ollama_model: str = field(
        default_factory=lambda: _get_secret("OLLAMA_MODEL", "llama3.1") or "llama3.1"
    )

    custom_base_url: str = field(
        default_factory=lambda: _get_secret("CUSTOM_OPENAI_BASE_URL", "")
    )
    custom_api_key: str = field(
        default_factory=lambda: _get_secret("CUSTOM_OPENAI_API_KEY", "")
    )
    custom_model: str = field(
        default_factory=lambda: _get_secret("CUSTOM_OPENAI_MODEL", "")
    )

    # Langfuse v5 configuration (supports both LANGFUSE_BASE_URL and LANGFUSE_HOST)
    langfuse_public_key: str = field(
        default_factory=lambda: _get_secret("LANGFUSE_PUBLIC_KEY", "")
    )
    langfuse_secret_key: str = field(
        default_factory=lambda: _get_secret("LANGFUSE_SECRET_KEY", "")
    )
    langfuse_base_url: str = field(
        default_factory=lambda: (
            _get_secret("LANGFUSE_BASE_URL", "")
            or _get_secret("LANGFUSE_HOST", "")
            or "https://cloud.langfuse.com"
        )
    )

    sla: SLAThresholds = field(default_factory=SLAThresholds)
    gen: GenerationParams = field(default_factory=GenerationParams)

    def get_active_llm_config(self) -> Tuple[str, str, str, str]:
        """Return (provider, base_url, api_key, model) for the active Live Mode provider."""
        provider = (self.llm_provider or "nvidia").lower()
        if provider == "nvidia":
            return (
                "nvidia",
                self.nvidia_base_url.strip(),
                self.nvidia_api_key.strip(),
                self.nvidia_model.strip(),
            )
        if provider == "openai":
            return (
                "openai",
                self.openai_base_url.strip(),
                self.openai_api_key.strip(),
                self.openai_model.strip(),
            )
        if provider == "ollama":
            return (
                "ollama",
                self.ollama_base_url.strip(),
                "ollama",
                self.ollama_model.strip(),
            )
        return (
            "custom_openai",
            self.custom_base_url.strip(),
            self.custom_api_key.strip(),
            self.custom_model.strip(),
        )

    def has_live_llm(self) -> bool:
        """Return True if an active Live Mode LLM endpoint is configured."""
        provider, base_url, api_key, model = self.get_active_llm_config()
        if not base_url or not model:
            return False
        if provider == "ollama":
            return True
        return bool(api_key)

    def has_langfuse(self) -> bool:
        """Return True if Langfuse credentials are configured."""
        return bool(
            self.langfuse_public_key.strip()
            and self.langfuse_secret_key.strip()
            and self.langfuse_base_url.strip()
        )

    def to_non_secret_dict(self) -> Dict[str, object]:
        """Serialize non-secret runtime settings for PostgreSQL persistence."""
        return {
            "demo_mode": self.demo_mode,
            "theme_mode": self.theme_mode,
            "llm_provider": self.llm_provider,
            "nvidia_base_url": self.nvidia_base_url,
            "nvidia_model": self.nvidia_model,
            "openai_base_url": self.openai_base_url,
            "openai_model": self.openai_model,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
            "langfuse_base_url": self.langfuse_base_url,
            "gen_temperature": self.gen.temperature,
            "gen_top_p": self.gen.top_p,
            "gen_max_tokens": self.gen.max_tokens,
            "gen_reasoning_effort": self.gen.reasoning_effort,
            "gen_stream": self.gen.stream,
            "sla_min_faithfulness": self.sla.min_faithfulness,
            "sla_min_answer_relevancy": self.sla.min_answer_relevancy,
            "sla_max_latency_ms": self.sla.max_latency_ms,
        }

    def apply_non_secret_dict(self, data: Dict[str, object]) -> None:
        """Restore non-secret preferences loaded from persistent storage."""
        if "demo_mode" in data:
            self.demo_mode = bool(data["demo_mode"])
        if "theme_mode" in data and data["theme_mode"] in {"dark", "light"}:
            self.theme_mode = str(data["theme_mode"])
        if "llm_provider" in data and isinstance(data["llm_provider"], str):
            self.llm_provider = data["llm_provider"]
        if "nvidia_base_url" in data and isinstance(data["nvidia_base_url"], str):
            self.nvidia_base_url = data["nvidia_base_url"]
        if "nvidia_model" in data and isinstance(data["nvidia_model"], str):
            self.nvidia_model = data["nvidia_model"]
        if "openai_base_url" in data and isinstance(data["openai_base_url"], str):
            self.openai_base_url = data["openai_base_url"]
        if "openai_model" in data and isinstance(data["openai_model"], str):
            self.openai_model = data["openai_model"]
        if "ollama_base_url" in data and isinstance(data["ollama_base_url"], str):
            self.ollama_base_url = data["ollama_base_url"]
        if "ollama_model" in data and isinstance(data["ollama_model"], str):
            self.ollama_model = data["ollama_model"]
        if "langfuse_base_url" in data and isinstance(data["langfuse_base_url"], str):
            self.langfuse_base_url = data["langfuse_base_url"]
        if "gen_temperature" in data:
            self.gen.temperature = float(data["gen_temperature"])  # type: ignore[arg-type]
        if "gen_top_p" in data:
            self.gen.top_p = float(data["gen_top_p"])  # type: ignore[arg-type]
        if "gen_max_tokens" in data:
            self.gen.max_tokens = int(data["gen_max_tokens"])  # type: ignore[arg-type]
        if "gen_reasoning_effort" in data and isinstance(data["gen_reasoning_effort"], str):
            self.gen.reasoning_effort = data["gen_reasoning_effort"]
        if "gen_stream" in data:
            self.gen.stream = bool(data["gen_stream"])
        if "sla_min_faithfulness" in data:
            self.sla.min_faithfulness = float(data["sla_min_faithfulness"])  # type: ignore[arg-type]
        if "sla_min_answer_relevancy" in data:
            self.sla.min_answer_relevancy = float(data["sla_min_answer_relevancy"])  # type: ignore[arg-type]
        if "sla_max_latency_ms" in data:
            self.sla.max_latency_ms = float(data["sla_max_latency_ms"])  # type: ignore[arg-type]


def estimate_cost_usd(
    model: Optional[str], prompt_tokens: int, completion_tokens: int
) -> Tuple[Optional[float], bool]:
    """Return (cost_usd, cost_verified) strictly when verified pricing data exists for the model."""
    if not model or model not in MODEL_PRICING_PER_1M:
        return None, False
    in_rate, out_rate = MODEL_PRICING_PER_1M[model]
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (
        completion_tokens / 1_000_000.0
    ) * out_rate
    return round(cost, 6), True
