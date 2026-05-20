"""ReAct-style agent loop driving MiMo via OpenAI tool-calling.

Each iteration:
  1. send messages to LLM with tool specs
  2. if assistant returns ``tool_calls``, dispatch each, append tool messages
  3. otherwise return the final text content

Bounded by ``max_iters`` to guard against infinite loops.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .llm import LLMClient
from .tools import REGISTRY, dispatch, specs


@dataclass
class AgentResult:
    answer: str
    iters: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        *,
        system: str,
        tool_names: list[str] | None = None,
        max_iters: int = 8,
        temperature: float = 0.3,
    ) -> None:
        self.llm = llm
        self.system = system
        self.tool_specs = specs(tool_names)
        self.tool_names = tool_names or list(REGISTRY.keys())
        self.max_iters = max_iters
        self.temperature = temperature

    async def run(self, user: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user},
        ]
        tool_calls_log: list[dict[str, Any]] = []

        for i in range(1, self.max_iters + 1):
            msg = await self.llm.chat(
                messages,
                tools=self.tool_specs,
                temperature=self.temperature,
            )
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or "",
            }
            if msg.get("tool_calls"):
                assistant_msg["tool_calls"] = msg["tool_calls"]
            messages.append(assistant_msg)

            calls = msg.get("tool_calls") or []
            if not calls:
                return AgentResult(
                    answer=msg.get("content") or "",
                    iters=i,
                    tool_calls=tool_calls_log,
                    messages=messages,
                )

            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                args_raw = fn.get("arguments", "{}")
                obs = await dispatch(name, args_raw)
                try:
                    args_pretty = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                except json.JSONDecodeError:
                    args_pretty = args_raw
                tool_calls_log.append({"name": name, "args": args_pretty, "result": obs})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "name": name,
                        "content": obs,
                    }
                )

        return AgentResult(
            answer="(max iterations reached without final answer)",
            iters=self.max_iters,
            tool_calls=tool_calls_log,
            messages=messages,
        )
