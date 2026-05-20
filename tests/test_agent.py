"""Tests for the agent ReAct loop — mocks LLM and verifies tool dispatch."""

from __future__ import annotations

import respx
from httpx import Response

from mimo_pal.agent import Agent
from mimo_pal.llm import LLMClient


def _final(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _tool_call(name: str, args_json: str, call_id: str = "call_1") -> dict:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args_json},
                        }
                    ],
                }
            }
        ]
    }


@respx.mock
async def test_agent_no_tools_direct_answer() -> None:
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=Response(200, json=_final("the answer is 42"))
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        agent = Agent(llm, system="be concise", max_iters=4)
        result = await agent.run("what is the meaning of life?")
    assert result.answer == "the answer is 42"
    assert result.iters == 1
    assert result.tool_calls == []


@respx.mock
async def test_agent_calls_tool_then_answers() -> None:
    route = respx.post("https://api.test/v1/chat/completions")
    route.mock(
        side_effect=[
            Response(200, json=_tool_call("calc", '{"expression": "6 * 7"}')),
            Response(200, json=_final("42")),
        ]
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        agent = Agent(llm, system="use tools", tool_names=["calc"], max_iters=4)
        result = await agent.run("what is 6 times 7?")
    assert result.answer == "42"
    assert result.iters == 2
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "calc"
    assert result.tool_calls[0]["result"] == "42"


@respx.mock
async def test_agent_max_iters_guard() -> None:
    """If LLM keeps calling tools forever, agent stops at max_iters."""
    respx.post("https://api.test/v1/chat/completions").mock(
        return_value=Response(200, json=_tool_call("now", "{}"))
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        agent = Agent(llm, system="loop", tool_names=["now"], max_iters=3)
        result = await agent.run("hi")
    assert result.iters == 3
    assert "max iterations" in result.answer.lower()
    assert len(result.tool_calls) == 3


@respx.mock
async def test_agent_handles_unknown_tool_gracefully() -> None:
    """If model invents a tool name, dispatch returns an error string and agent recovers."""
    route = respx.post("https://api.test/v1/chat/completions")
    route.mock(
        side_effect=[
            Response(200, json=_tool_call("imaginary_tool", "{}")),
            Response(200, json=_final("sorry, I made up a tool")),
        ]
    )
    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        agent = Agent(llm, system="careful", max_iters=4)
        result = await agent.run("anything")
    assert result.iters == 2
    assert "made up" in result.answer
    assert "unknown tool" in result.tool_calls[0]["result"]
