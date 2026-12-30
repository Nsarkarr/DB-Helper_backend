from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import Settings
from .errors import LLMGenerationError, LLMUnavailableError

logger = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    model: str
    latency_ms: float


class LLMClient(Protocol):
    provider: str
    model: str

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult: ...

    async def health(self) -> tuple[bool, str, float]: ...

    async def close(self) -> None: ...


class OllamaClient:
    provider = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model
        self._client = httpx.AsyncClient(
            base_url=settings.llm_base_url.rstrip("/"),
            timeout=httpx.Timeout(
                settings.llm_timeout_seconds,
                connect=min(10, settings.llm_timeout_seconds),
            ),
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.settings.llm_temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.settings.llm_max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if self.settings.llm_disable_thinking:
            payload["think"] = False
        started = time.perf_counter()
        try:
            response = await self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(
                f"Ollama request timed out after {self.settings.llm_timeout_seconds}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Ollama request failed: {exc}") from exc
        latency = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            detail = _safe_detail(response)
            if response.status_code == 404:
                raise LLMUnavailableError(
                    f"Ollama model '{self.model}' is not available. Pull it with: ollama pull {self.model}"
                )
            raise LLMUnavailableError(f"Ollama returned HTTP {response.status_code}: {detail}")
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMGenerationError("Ollama returned a non-JSON response") from exc
        message = data.get("message") or {}
        content = (message.get("content") or "").strip()
        if not content:
            raise LLMGenerationError("Ollama returned an empty response")
        return LLMResult(
            text=content,
            model=str(data.get("model") or self.model),
            latency_ms=latency,
        )

    async def health(self) -> tuple[bool, str, float]:
        started = time.perf_counter()
        timeout = httpx.Timeout(self.settings.llm_health_timeout_seconds)
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.llm_base_url.rstrip("/"), timeout=timeout
            ) as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                data = response.json()
                names = {str(model.get("name", "")) for model in data.get("models", [])}
                wanted = self.model
                found = wanted in names or f"{wanted}:latest" in names or any(
                    name.split(":")[0] == wanted.split(":")[0] for name in names
                )
                elapsed = (time.perf_counter() - started) * 1000
                if not found:
                    return (
                        False,
                        f"Ollama is running but model '{wanted}' is not pulled.",
                        elapsed,
                    )
                return True, f"Ollama model '{wanted}' is ready.", elapsed
        except Exception as exc:  # noqa: BLE001 - health endpoint must not raise
            elapsed = (time.perf_counter() - started) * 1000
            return False, f"Ollama is unavailable: {exc.__class__.__name__}", elapsed

    async def close(self) -> None:
        await self._client.aclose()


class OpenAICompatibleClient:
    provider = "openai"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model
        base = settings.llm_base_url.rstrip("/")
        if base.endswith("/v1"):
            self._chat_url = f"{base}/chat/completions"
            self._models_url = f"{base}/models"
        else:
            self._chat_url = f"{base}/v1/chat/completions"
            self._models_url = f"{base}/v1/models"
        headers = {}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"
        self._headers = headers
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                settings.llm_timeout_seconds,
                connect=min(10, settings.llm_timeout_seconds),
            )
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.settings.llm_max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            response = await self._client.post(
                self._chat_url, json=payload, headers=self._headers
            )
            if response.status_code == 400 and json_mode:
                # Some llama.cpp builds reject response_format; retry once without it.
                payload.pop("response_format", None)
                response = await self._client.post(
                    self._chat_url, json=payload, headers=self._headers
                )
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError("The model request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"The model request failed: {exc}") from exc
        latency = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            raise LLMUnavailableError(
                f"Model server returned HTTP {response.status_code}: {_safe_detail(response)}"
            )
        try:
            data = response.json()
            content = (data["choices"][0]["message"]["content"] or "").strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMGenerationError("The model server returned an unexpected response") from exc
        if not content:
            raise LLMGenerationError("The model returned an empty response")
        return LLMResult(
            text=content,
            model=str(data.get("model") or self.model),
            latency_ms=latency,
        )

    async def health(self) -> tuple[bool, str, float]:
        started = time.perf_counter()
        timeout = httpx.Timeout(self.settings.llm_health_timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout, headers=self._headers) as client:
                response = await client.get(self._models_url)
                response.raise_for_status()
                data = response.json()
                models = {str(item.get("id", "")) for item in data.get("data", [])}
                elapsed = (time.perf_counter() - started) * 1000
                if models and self.model not in models and not any(
                    name.split(":")[0] == self.model.split(":")[0] for name in models
                ):
                    return False, f"Model '{self.model}' is not listed by the server.", elapsed
                return True, f"Model '{self.model}' is ready.", elapsed
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - started) * 1000
            return False, f"Model server is unavailable: {exc.__class__.__name__}", elapsed

    async def close(self) -> None:
        await self._client.aclose()


class MockLLMClient:
    """Deterministic client for tests and local contract checks."""

    provider = "mock"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = "mock-model"
        self.responses: list[str] = []
        self.calls: list[list[dict[str, str]]] = []
        self._lock = asyncio.Lock()

    def queue(self, *responses: str) -> None:
        self.responses.extend(responses)

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        async with self._lock:
            self.calls.append(messages)
            if not self.responses:
                raise LLMGenerationError("Mock LLM has no queued responses")
            text = self.responses.pop(0)
        return LLMResult(text=text, model=self.model, latency_ms=1.0)

    async def health(self) -> tuple[bool, str, float]:
        return True, "Mock LLM is ready.", 0.1

    async def close(self) -> None:
        return None


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "mock":
        return MockLLMClient(settings)
    if settings.llm_provider == "openai":
        return OpenAICompatibleClient(settings)
    return OllamaClient(settings)


def _safe_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            detail = data.get("detail") or data.get("error") or data.get("message")
            if detail:
                return str(detail)[:300]
    except ValueError:
        pass
    return response.text[:300].replace("\n", " ")


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output, tolerating fences and prose."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Find the first balanced JSON object in the response.
    start = candidate.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(candidate)):
            char = candidate[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    snippet = candidate[start : index + 1]
                    try:
                        data = json.loads(snippet)
                        if isinstance(data, dict):
                            return data
                    except json.JSONDecodeError:
                        break
    raise LLMGenerationError("The model did not return a valid JSON object")


def clean_sql(text: str) -> str:
    """Extract a SQL statement from a plain-text or fenced model response."""
    candidate = text.strip()
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    candidate = re.sub(r"^\s*(?:sql|query)\s*[:\-]\s*", "", candidate, flags=re.IGNORECASE)
    return candidate.strip()
