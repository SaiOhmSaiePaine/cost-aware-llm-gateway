"""Async client for any OpenAI-compatible server: Ollama (dev) or vLLM (GPU prod)."""
from collections.abc import Sequence
from typing import Any

import httpx

from src.client.base import ChatTurn, FinishReason, LLMClient, LLMResult, UpstreamError


class OpenAICompatibleClient(LLMClient):
    """Calls POST {base_url}/chat/completions over a pooled httpx.AsyncClient."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        api_key: str | None = None,
        default_max_tokens: int | None = 512,
    ) -> None:
        self.name = f"local:{model}"
        self._model = model
        self._default_max_tokens = default_max_tokens
        clean_key = api_key.strip() if api_key else ""
        headers = {"Authorization": f"Bearer {clean_key}"} if clean_key else None
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout_seconds, headers=headers)

    async def complete(
        self,
        messages: Sequence[ChatTurn],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
        }
        effective_max_tokens = max_tokens if max_tokens is not None else self._default_max_tokens
        if effective_max_tokens is not None:
            payload["max_tokens"] = effective_max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
            
        try:
            response = await self._http.post("/chat/completions", json=payload)
            response.raise_for_status()
            body: dict[str, Any] = response.json()
            choice: dict[str, Any] = body["choices"][0]
            text: str = choice["message"]["content"]
            finish_reason: FinishReason = "length" if choice.get("finish_reason") == "length" else "stop"

        except httpx.TimeoutException as exc:
            raise UpstreamError(self.name, f"timeout: {exc!r}") from exc
        
        except httpx.HTTPError as exc:
            raise UpstreamError(self.name, f"http error: {exc!r}") from exc
        
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise UpstreamError(self.name, f"malformed response: {exc!r}") from exc

        if not isinstance(text, str) or not text:
            raise UpstreamError(self.name, "empty response")

        usage: dict[str, Any] = body.get("usage") or {}
        return LLMResult(
            text=text,
            model=self._model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=finish_reason,
        )

    async def aclose(self) -> None:
        await self._http.aclose()
