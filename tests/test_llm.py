"""Tests for the LLMClient — fully mocked, no network."""

from __future__ import annotations

import pytest
import respx
from httpx import Response

from mimo_pal.llm import LLMClient, LLMError


@respx.mock
async def test_chat_basic() -> None:
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "hello world"}}
                ]
            },
        )
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        msg = await llm.chat([{"role": "user", "content": "hi"}])
    assert msg["content"] == "hello world"


@respx.mock
async def test_chat_with_tool_calls() -> None:
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "now", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ]
            },
        )
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        msg = await llm.chat(
            [{"role": "user", "content": "what time"}],
            tools=[{"type": "function", "function": {"name": "now", "parameters": {"type": "object"}}}],
        )
    assert msg["tool_calls"][0]["function"]["name"] == "now"


@respx.mock
async def test_chat_http_error() -> None:
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=Response(401, text="unauthorized")
    )
    async with LLMClient("https://api.test/v1", "bad", "model-x") as llm:
        with pytest.raises(LLMError, match="HTTP 401"):
            await llm.chat([{"role": "user", "content": "hi"}])


@respx.mock
async def test_chat_malformed_response() -> None:
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=Response(200, json={"unexpected": "shape"})
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        with pytest.raises(LLMError, match="malformed"):
            await llm.chat([{"role": "user", "content": "hi"}])


@respx.mock
async def test_chat_authorization_header_set() -> None:
    captured = {}

    def handler(request):  # type: ignore[no-untyped-def]
        captured["auth"] = request.headers.get("authorization", "")
        return Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        )

    respx.post("https://api.test/v1/chat/completions").mock(side_effect=handler)
    async with LLMClient("https://api.test/v1", "sk-secret", "model-x") as llm:
        await llm.chat([{"role": "user", "content": "hi"}])
    assert captured["auth"] == "Bearer sk-secret"


@respx.mock
async def test_chat_no_auth_header_when_key_empty() -> None:
    captured = {}

    def handler(request):  # type: ignore[no-untyped-def]
        captured["auth"] = request.headers.get("authorization")
        return Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        )

    respx.post("https://api.test/v1/chat/completions").mock(side_effect=handler)
    async with LLMClient("https://api.test/v1", "", "model-x") as llm:
        await llm.chat([{"role": "user", "content": "hi"}])
    assert captured["auth"] is None
