"""Tests for the journal command: lenient JSON parsing, file append, reflect."""

from __future__ import annotations

import json
import os
import tempfile

import respx
from httpx import Response

from mimo_pal.journal import _parse_json_lenient, append_entry, make_entry, reflect
from mimo_pal.llm import LLMClient


def test_parse_json_pure() -> None:
    parsed = _parse_json_lenient('{"reflection": "ok", "actions": ["a", "b"]}')
    assert parsed["reflection"] == "ok"
    assert parsed["actions"] == ["a", "b"]


def test_parse_json_in_fence() -> None:
    text = '```json\n{"reflection": "fine", "actions": []}\n```'
    parsed = _parse_json_lenient(text)
    assert parsed["reflection"] == "fine"
    assert parsed["actions"] == []


def test_parse_json_with_prose() -> None:
    text = 'Here is your reflection:\n{"reflection": "x", "actions": ["y"]}\nHope that helps.'
    parsed = _parse_json_lenient(text)
    assert parsed["reflection"] == "x"


def test_parse_json_fallback() -> None:
    parsed = _parse_json_lenient("just plain prose with no json")
    assert "plain prose" in parsed["reflection"]
    assert parsed["actions"] == []


def test_make_entry_fields() -> None:
    e = make_entry("hello world", mood="ok", tags=["work", "code"])
    assert e.text == "hello world"
    assert e.mood == "ok"
    assert e.tags == ["work", "code"]
    assert "T" in e.timestamp


def test_append_entry_writes_jsonl() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "deep", "journal.jsonl")
        e1 = make_entry("first", None, [])
        e1.reflection = "r1"
        e1.actions = ["a1"]
        append_entry(path, e1)
        e2 = make_entry("second", "happy", ["tag"])
        e2.reflection = "r2"
        e2.actions = []
        append_entry(path, e2)

        with open(path, encoding="utf-8") as f:
            lines = f.read().strip().split("\n")
        assert len(lines) == 2
        d1 = json.loads(lines[0])
        d2 = json.loads(lines[1])
        assert d1["text"] == "first"
        assert d1["actions"] == ["a1"]
        assert d2["mood"] == "happy"


@respx.mock
async def test_reflect_parses_json_response() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": '{"reflection": "you handled it well", "actions": ["sleep early", "review code"]}',
                }
            }
        ]
    }
    respx.post("https://api.test/v1/chat/completions").mock(return_value=Response(200, json=payload))

    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        reflection, actions = await reflect(llm, "long day at work")

    assert "handled it well" in reflection
    assert actions == ["sleep early", "review code"]


@respx.mock
async def test_reflect_handles_messy_response() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Sure! Here:\n```json\n{\"reflection\": \"keep going\", \"actions\": []}\n```",
                }
            }
        ]
    }
    respx.post("https://api.test/v1/chat/completions").mock(return_value=Response(200, json=payload))

    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        reflection, actions = await reflect(llm, "tired")

    assert reflection == "keep going"
    assert actions == []
