"""Tests for the brief command: data collection (mocked) + synthesis prompt."""

from __future__ import annotations

import respx
from httpx import Response

from mimo_pal.brief import BriefData, collect, render_raw, synthesize
from mimo_pal.config import Settings
from mimo_pal.llm import LLMClient


def test_render_raw_id() -> None:
    data = BriefData(
        now="2026-05-20T10:00:00+00:00 (UTC)",
        weather="Jakarta: now 30°C, RH 70%",
        crypto=[("bitcoin", "bitcoin = 65000 USD (+2% 24h)")],
        headlines=[("https://feed.test/rss", "- Headline 1\n- Headline 2")],
    )
    out = render_raw(data, "id")
    assert "Brief Pagi" in out
    assert "Jakarta" in out
    assert "Headline 1" in out
    assert "bitcoin = 65000" in out


def test_render_raw_en() -> None:
    data = BriefData(now="t", weather="w", crypto=[], headlines=[])
    out = render_raw(data, "en")
    assert "Morning Brief" in out


@respx.mock
async def test_collect_fans_out_to_tools(monkeypatch) -> None:
    # mock weather geocoding + forecast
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
                    "wind_speed_10m": 5.0,
                },
                "daily": {
                    "temperature_2m_max": [33.0],
                    "temperature_2m_min": [25.0],
                    "precipitation_probability_max": [40],
                },
            },
        )
    )
    # mock coingecko
    respx.get("https://api.coingecko.com/api/v3/simple/price").mock(
        return_value=Response(
            200,
            json={"bitcoin": {"usd": 65000.0, "usd_24h_change": 1.5}},
        )
    )
    # avoid network for feedparser by passing an empty feed env
    monkeypatch.setenv("MIMO_RSS", "")

    s = Settings.load()
    data = await collect(s, coins=["bitcoin"], feed_limit=3)

    assert data.crypto[0][0] == "bitcoin"
    assert "65000" in data.crypto[0][1]
    assert "Jakarta" in data.weather
    assert data.headlines == []  # empty feed list


@respx.mock
async def test_synthesize_calls_llm_with_locale_id() -> None:
    captured = {}

    def handler(request):  # type: ignore[no-untyped-def]
        captured["body"] = request.read().decode()
        return Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ringkasan harian"}}]},
        )

    respx.post("https://api.test/v1/chat/completions").mock(side_effect=handler)
    data = BriefData(now="t", weather="w", crypto=[("bitcoin", "x")], headlines=[])

    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        out = await synthesize(llm, data, locale="id")
    assert out == "ringkasan harian"
    assert "Bahasa Indonesia" in captured["body"]


@respx.mock
async def test_synthesize_calls_llm_with_locale_en() -> None:
    captured = {}

    def handler(request):  # type: ignore[no-untyped-def]
        captured["body"] = request.read().decode()
        return Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "daily digest"}}]},
        )

    respx.post("https://api.test/v1/chat/completions").mock(side_effect=handler)
    data = BriefData(now="t", weather="w", crypto=[], headlines=[])

    async with LLMClient("https://api.test/v1", "sk-x", "model-x") as llm:
        out = await synthesize(llm, data, locale="en")
    assert out == "daily digest"
    assert "English" in captured["body"]
