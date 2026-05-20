"""Tests for individual tools — fully mocked, no network."""

from __future__ import annotations

import pytest
import respx
from httpx import Response

from mimo_pal.tools import REGISTRY, dispatch


async def test_calc_basic() -> None:
    out = await dispatch("calc", {"expression": "2 + 3 * 4"})
    assert out == "14"


async def test_calc_math_funcs() -> None:
    out = await dispatch("calc", {"expression": "sqrt(16) + pi"})
    assert out.startswith("7.14")


async def test_calc_rejects_arbitrary_code() -> None:
    out = await dispatch("calc", {"expression": "__import__('os').system('echo hi')"})
    assert out.startswith("error")


async def test_calc_empty() -> None:
    out = await dispatch("calc", {"expression": ""})
    assert out == "error: empty expression"


async def test_now_returns_iso() -> None:
    out = await dispatch("now", {})
    # ISO 8601 UTC datetime + label
    assert "T" in out
    assert "+00:00" in out or "Z" in out


async def test_dispatch_unknown_tool() -> None:
    out = await dispatch("does_not_exist", {})
    assert "unknown tool" in out


async def test_dispatch_invalid_json_args() -> None:
    out = await dispatch("calc", "{not json")
    assert "invalid json" in out


@respx.mock
async def test_web_search_summary() -> None:
    respx.get("https://api.duckduckgo.com/").mock(
        return_value=Response(
            200,
            json={
                "AbstractText": "Bitcoin is a cryptocurrency.",
                "RelatedTopics": [
                    {"Text": "BTC ticker"},
                    {"Text": "Satoshi Nakamoto"},
                ],
            },
        )
    )
    out = await dispatch("web_search", {"query": "bitcoin"})
    assert "Bitcoin is a cryptocurrency" in out
    assert "BTC ticker" in out


@respx.mock
async def test_fetch_url_strips_html() -> None:
    html = "<html><script>alert(1)</script><body><h1>Hi</h1><p>World</p></body></html>"
    respx.get("https://example.test/page").mock(return_value=Response(200, text=html))
    out = await dispatch("fetch_url", {"url": "https://example.test/page"})
    assert "Hi" in out
    assert "World" in out
    assert "alert(1)" not in out
    assert "<" not in out


async def test_fetch_url_rejects_non_http() -> None:
    out = await dispatch("fetch_url", {"url": "file:///etc/passwd"})
    assert out.startswith("error")


@respx.mock
async def test_crypto_price() -> None:
    respx.get("https://api.coingecko.com/api/v3/simple/price").mock(
        return_value=Response(
            200,
            json={"bitcoin": {"usd": 65000.5, "usd_24h_change": 2.34}},
        )
    )
    out = await dispatch("crypto_price", {"symbol": "bitcoin", "vs": "usd"})
    assert "65000.5" in out
    assert "+2.34%" in out


@respx.mock
async def test_crypto_price_unknown() -> None:
    respx.get("https://api.coingecko.com/api/v3/simple/price").mock(
        return_value=Response(200, json={})
    )
    out = await dispatch("crypto_price", {"symbol": "fakecoin"})
    assert "unknown symbol" in out


@respx.mock
async def test_weather_happy_path() -> None:
    respx.get("https://geocoding-api.open-meteo.com/v1/search").mock(
        return_value=Response(
            200,
            json={"results": [{"latitude": -6.2, "longitude": 106.8, "name": "Jakarta"}]},
        )
    )
    respx.get("https://api.open-meteo.com/v1/forecast").mock(
        return_value=Response(
            200,
            json={
                "current": {
                    "temperature_2m": 30.0,
                    "relative_humidity_2m": 70,
                    "wind_speed_10m": 8.0,
                },
                "daily": {
                    "temperature_2m_max": [33.0],
                    "temperature_2m_min": [25.0],
                    "precipitation_probability_max": [40],
                },
            },
        )
    )
    out = await dispatch("weather", {"location": "Jakarta"})
    assert "Jakarta" in out
    assert "30" in out
    assert "rain 40%" in out


@respx.mock
async def test_weather_unknown_location() -> None:
    respx.get("https://geocoding-api.open-meteo.com/v1/search").mock(
        return_value=Response(200, json={"results": []})
    )
    out = await dispatch("weather", {"location": "Nowhereville"})
    assert "not found" in out


def test_all_tools_have_specs() -> None:
    """Every registered tool exposes a valid OpenAI tool spec."""
    for name, tool in REGISTRY.items():
        spec = tool.spec()
        assert spec["type"] == "function"
        assert spec["function"]["name"] == name
        assert "parameters" in spec["function"]
        assert spec["function"]["parameters"]["type"] == "object"


@pytest.mark.parametrize("tool_name", list(REGISTRY.keys()))
def test_tool_descriptions_are_meaningful(tool_name: str) -> None:
    """Descriptions must be at least 20 chars to be useful for the model."""
    assert len(REGISTRY[tool_name].description) >= 20
