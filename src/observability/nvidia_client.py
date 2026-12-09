"""NVIDIA Build (and OpenAI-compatible) inference client with streaming, retries, and structured error handling."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

from src.config import sanitize_secret


@dataclass
class LiveCompletionResult:
    """Structured result from a genuine OpenAI-compatible / NVIDIA API completion."""

    content: str
    reasoning_content: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int
    usage_reported: bool


class LiveInferenceError(RuntimeError):
    """Readable error raised when Live Mode inference fails (never masked with mocks)."""

    def __init__(self, status_code: Optional[int], message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


def format_api_error(exc: Exception, provider: str = "nvidia") -> Tuple[Optional[int], str]:
    """Translate OpenAI/NVIDIA SDK exceptions into clear, secret-free user diagnostics."""
    label = provider.upper()
    if isinstance(exc, AuthenticationError):
        return (
            401,
            f"{label} HTTP 401 Unauthorized: Invalid or revoked API key. "
            f"Verify your key in .env, Streamlit Cloud Secrets (Manage app -> Settings -> Secrets), or Settings.",
        )
    if isinstance(exc, PermissionDeniedError):
        return 403, f"{label} HTTP 403 Forbidden: Your API key does not have access to this model or endpoint."
    if isinstance(exc, BadRequestError):
        return 400, f"{label} HTTP 400 Bad Request: Check model ID and request parameters ({exc})."
    if isinstance(exc, UnprocessableEntityError):
        return 422, f"{label} HTTP 422 Unprocessable Entity: Invalid model parameter or payload ({exc})."
    if isinstance(exc, RateLimitError):
        return 429, f"{label} HTTP 429 Rate Limit Exceeded: Quota or concurrency limit reached. Retry shortly."
    if isinstance(exc, APITimeoutError):
        return None, f"{label} Timeout Error: Request exceeded the configured timeout window."
    if isinstance(exc, APIConnectionError):
        return None, f"{label} Network Connection Error: Could not reach endpoint. Check URL and internet connection."
    if isinstance(exc, APIStatusError):
        code = getattr(exc, "status_code", None)
        if code and code >= 500:
            return code, f"{label} HTTP {code} Server Error: Upstream service returned an internal error."
        return code, f"{label} HTTP {code or 'API'} Error: {exc}"
    return None, f"{label} Inference Error ({type(exc).__name__}): {exc}"


def _extract_usage(usage_obj: Any) -> Tuple[int, int, int, int, bool]:
    if usage_obj is None:
        return 0, 0, 0, 0, False
    p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    t_tok = int(getattr(usage_obj, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
    r_tok = 0
    details = getattr(usage_obj, "completion_tokens_details", None)
    if details is not None:
        r_tok = int(getattr(details, "reasoning_tokens", 0) or 0)
    return p_tok, c_tok, t_tok, r_tok, True


def create_chat_completion(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_tokens: int = 1024,
    reasoning_effort: Optional[str] = "low",
    stream: bool = False,
    timeout_sec: float = 60.0,
    on_token: Optional[Callable[[str], None]] = None,
) -> LiveCompletionResult:
    """Execute a genuine streaming or non-streaming chat completion request."""
    cleaned_key = sanitize_secret(api_key) or "ollama"
    client = OpenAI(
        base_url=base_url.strip(),
        api_key=cleaned_key,
        timeout=timeout_sec,
        max_retries=2,
    )

    kwargs: Dict[str, Any] = {
        "model": model.strip(),
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
    }
    if reasoning_effort and reasoning_effort.lower() not in {"none", "off", ""}:
        kwargs["reasoning_effort"] = reasoning_effort.lower()

    t0 = time.perf_counter()
    try:
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
            stream_resp = client.chat.completions.create(**kwargs)
            content_parts: List[str] = []
            reasoning_parts: List[str] = []
            final_usage = None
            for chunk in stream_resp:
                if getattr(chunk, "choices", None):
                    delta = chunk.choices[0].delta
                    if delta is not None:
                        c_piece = getattr(delta, "content", None)
                        if c_piece:
                            content_parts.append(c_piece)
                            if on_token is not None:
                                on_token(c_piece)
                        r_piece = getattr(delta, "reasoning_content", None)
                        if r_piece:
                            reasoning_parts.append(r_piece)
                if getattr(chunk, "usage", None) is not None:
                    final_usage = chunk.usage

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            content_text = "".join(content_parts).strip()
            reasoning_text = "".join(reasoning_parts).strip()
            p_tok, c_tok, t_tok, r_tok, usage_ok = _extract_usage(final_usage)
        else:
            resp = client.chat.completions.create(**kwargs)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = resp.choices[0].message
            content_text = (getattr(msg, "content", None) or "").strip()
            reasoning_text = (getattr(msg, "reasoning_content", None) or "").strip()
            p_tok, c_tok, t_tok, r_tok, usage_ok = _extract_usage(getattr(resp, "usage", None))

        if not content_text and reasoning_text:
            content_text = (
                "[Model exhausted max_tokens during reasoning before emitting final answer. "
                "Increase max_tokens in Settings or Playground.]"
            )

        return LiveCompletionResult(
            content=content_text,
            reasoning_content=reasoning_text,
            model=model.strip(),
            latency_ms=latency_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            reasoning_tokens=r_tok,
            usage_reported=usage_ok,
        )
    except Exception as exc:
        code, msg = format_api_error(exc, provider=provider)
        raise LiveInferenceError(code, msg) from exc


def test_llm_connection(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: Optional[str] = "low",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Run a genuine lightweight chat completion test against the configured endpoint."""
    try:
        res = create_chat_completion(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=[{"role": "user", "content": "Respond with exactly: AgentLens connection verified."}],
            temperature=0.0,
            top_p=0.9,
            max_tokens=512,
            reasoning_effort=reasoning_effort,
            stream=False,
            timeout_sec=30.0,
        )
        return (
            True,
            f"Connected to {provider.upper()} ({res.model}) in {res.latency_ms:.0f} ms.",
            {
                "response": res.content,
                "reasoning_content": res.reasoning_content,
                "latency_ms": res.latency_ms,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.total_tokens,
                "reasoning_tokens": res.reasoning_tokens,
                "usage_reported": res.usage_reported,
            },
        )
    except LiveInferenceError as exc:
        return False, str(exc), {"status_code": exc.status_code}
    except Exception as exc:
        _, msg = format_api_error(exc, provider=provider)
        return False, msg, {}
