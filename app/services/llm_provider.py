from __future__ import annotations

import asyncio
import time
from typing import Any, Protocol

import httpx
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMProviderError
from app.core.logging import get_logger

logger = get_logger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMResponse(BaseModel):
    """Normalized LLM generation output with latency and token accounting."""

    content: str
    model: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = 0.0


class BaseLLMProvider(Protocol):
    """Protocol implemented by async LLM providers."""

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse: ...


def _extract_message_text(raw_content: Any) -> str:
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    return ""


class OpenAICompatibleLLMProvider:
    """Async OpenAI-compatible HTTP provider (configured by default for Gemini API)."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model_name: str,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.backoff_base_seconds = max(0.0, backoff_base_seconds)
        self._client = client

    async def _post_once(self, payload: dict[str, Any]) -> httpx.Response:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self._client is not None:
            return await self._client.post(
                url, json=payload, headers=headers, timeout=self.timeout_seconds
            )
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await client.post(url, json=payload, headers=headers)

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if not self.api_key:
            raise LLMProviderError(
                "Missing API key for OpenAI-compatible LLM provider "
                "(set OPENAI_API_KEY or GEMINI_API_KEY)."
            )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }

        last_exc: Exception | None = None
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._post_once(payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise LLMProviderError(
                    f"OpenAI-compatible request failed after {attempt + 1} attempts: {exc}",
                    details={"model": self.model_name, "error_type": type(exc).__name__},
                ) from exc

            if resp.status_code in _RETRYABLE_STATUS_CODES:
                if attempt < self.max_retries:
                    retry_after_raw = resp.headers.get("Retry-After")
                    delay = self.backoff_base_seconds * (2**attempt)
                    if retry_after_raw:
                        try:
                            delay = max(delay, min(float(retry_after_raw), 60.0))
                        except ValueError:
                            pass
                    logger.warning(
                        "LLM HTTP %d on attempt %d/%d; retrying in %.2fs",
                        resp.status_code,
                        attempt + 1,
                        self.max_retries + 1,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise LLMProviderError(
                    f"LLM API returned HTTP {resp.status_code} after retries: {resp.text[:300]}",
                    details={"status_code": resp.status_code, "model": self.model_name},
                )

            if resp.status_code >= 400:
                raise LLMProviderError(
                    f"LLM API error HTTP {resp.status_code}: {resp.text[:300]}",
                    details={"status_code": resp.status_code, "model": self.model_name},
                )

            try:
                data = resp.json()
                if not isinstance(data, dict):
                    raise TypeError("Response JSON root must be an object")
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise ValueError("Missing or invalid 'choices' in response payload")
                message = choices[0].get("message")
                if not isinstance(message, dict):
                    raise TypeError("Missing or invalid 'message' in response payload")
                content = _extract_message_text(message.get("content"))
                if not content:
                    raise ValueError("Empty assistant message content")
                raw_usage = data.get("usage")
                usage = raw_usage if isinstance(raw_usage, dict) else {}
            except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                raise LLMProviderError(
                    f"Malformed response payload from OpenAI-compatible API: {exc}",
                    details={"model": self.model_name},
                ) from exc

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                content=content,
                model=self.model_name,
                provider=self.provider_name,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                latency_ms=latency_ms,
            )

        raise LLMProviderError(
            f"OpenAI-compatible request exhausted retries: {last_exc}",
            details={"model": self.model_name},
        )


class OllamaLLMProvider:
    """Async Ollama HTTP provider calling /api/chat without blocking FastAPI event loop."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen3:8b",
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self._client = client

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.1},
        }
        t0 = time.perf_counter()
        try:
            if self._client is not None:
                resp = await self._client.post(
                    url, json=payload, timeout=self.timeout_seconds
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(url, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise LLMProviderError(
                f"Ollama request failed ({type(exc).__name__}): {exc}",
                details={"base_url": self.base_url, "model": self.model_name},
            ) from exc

        if resp.status_code >= 400:
            raise LLMProviderError(
                f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}",
                details={"status_code": resp.status_code, "model": self.model_name},
            )

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise TypeError("Response JSON root must be an object")
            message_obj = data.get("message")
            if not isinstance(message_obj, dict):
                raise TypeError("Missing or invalid 'message' in Ollama payload")
            content = _extract_message_text(message_obj.get("content"))
            if not content:
                raise ValueError("Missing 'message.content' in Ollama payload")
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            raise LLMProviderError(
                f"Malformed response payload from Ollama: {exc}",
                details={"model": self.model_name},
            ) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content=content,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            latency_ms=latency_ms,
        )


def create_llm_provider(settings: Settings | None = None) -> BaseLLMProvider:
    """Instantiate configured async LLM backend (openai_compatible or ollama)."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "ollama":
        return OllamaLLMProvider(
            base_url=cfg.ollama_base_url,
            model_name=cfg.ollama_model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    return OpenAICompatibleLLMProvider(
        base_url=cfg.openai_base_url,
        api_key=cfg.resolve_api_key(),
        model_name=cfg.openai_model,
        timeout_seconds=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
    )


class LLMProvider:
    """Backward-compatible async LLM facade delegating to the configured provider."""

    def __init__(self, model_name: str | None = None, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        if model_name:
            if cfg.llm_provider == "ollama":
                cfg = cfg.model_copy(update={"ollama_model": model_name})
            else:
                cfg = cfg.model_copy(update={"openai_model": model_name})
        self._delegate = create_llm_provider(cfg)

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = await self._delegate.generate(system_prompt, user_prompt)
        return resp.content
