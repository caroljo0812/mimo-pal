"""OpenAI-compatible chat client with native tool-calling.

Works against any endpoint that speaks the OpenAI Chat Completions schema:
- HuggingFace Inference Endpoints (MiMo V2.5 Pro served via TGI/vLLM)
- self-hosted vLLM with `--enable-auto-tool-choice`
- OpenRouter, Together, etc. when they list MiMo

Returns the raw assistant message dict so the agent loop can branch on
`tool_calls` vs final `content`.
"""

from __future__ import annotations

from typing import Any

import httpx


class LLMError(RuntimeError):
    """Raised when the chat endpoint returns a non-2xx or malformed payload."""


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> LLMClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
            self._owns_client = True

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        try:
            r = await self._client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as e:
            raise LLMError(f"network error: {e}") from e

        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")

        try:
            data = r.json()
            return data["choices"][0]["message"]
        except (KeyError, IndexError, ValueError) as e:
            raise LLMError(f"malformed response: {r.text[:500]}") from e
