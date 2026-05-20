"""Tool registry for the agentic loop.

Each tool exposes:
- a JSON schema (OpenAI tool spec) the model sees
- an async ``run(args) -> str`` returning a short text observation

All tools are network-light, free, and keyless. Override or extend by
appending to ``REGISTRY`` before constructing :class:`Agent`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import feedparser
import httpx


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], Awaitable[str]]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ─── tool implementations ─────────────────────────────────────────────────────


async def _now(args: dict[str, Any]) -> str:
    tz = args.get("tz", "UTC")
    now = datetime.now(timezone.utc)
    return f"{now.isoformat()} ({tz})"


async def _calc(args: dict[str, Any]) -> str:
    expr = str(args.get("expression", "")).strip()
    if not expr:
        return "error: empty expression"
    if not re.fullmatch(r"[0-9eE\.\+\-\*\/\(\)\s\,\%\^]+|[a-z_\(\)\,\.\s0-9\+\-\*\/]+", expr):
        return "error: only numeric expressions allowed"
    safe = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
    safe["abs"] = abs
    safe["round"] = round
    try:
        return str(eval(expr, {"__builtins__": {}}, safe))  # noqa: S307 — sandboxed
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


async def _web_search(args: dict[str, Any], *, client: httpx.AsyncClient | None = None) -> str:
    q = str(args.get("query", "")).strip()
    if not q:
        return "error: empty query"
    own = client is None
    cli = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
    try:
        r = await cli.get(
            "https://api.duckduckgo.com/",
            params={"q": q, "format": "json", "no_redirect": "1", "no_html": "1"},
        )
        data = r.json()
        out: list[str] = []
        if data.get("AbstractText"):
            out.append(f"Abstract: {data['AbstractText']}")
        for t in data.get("RelatedTopics", [])[:5]:
            if isinstance(t, dict) and t.get("Text"):
                out.append(f"- {t['Text']}")
        return "\n".join(out) if out else "no results"
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"
    finally:
        if own:
            await cli.aclose()


async def _fetch_url(args: dict[str, Any], *, client: httpx.AsyncClient | None = None) -> str:
    url = str(args.get("url", "")).strip()
    if not url.startswith(("http://", "https://")):
        return "error: url must start with http(s)"
    own = client is None
    cli = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        r = await cli.get(url, headers={"User-Agent": "mimo-pal/0.1"})
        text = r.text
        text = re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:3500]
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"
    finally:
        if own:
            await cli.aclose()


async def _crypto_price(
    args: dict[str, Any], *, client: httpx.AsyncClient | None = None
) -> str:
    sym = str(args.get("symbol", "bitcoin")).lower()
    vs = str(args.get("vs", "usd")).lower()
    own = client is None
    cli = client or httpx.AsyncClient(timeout=15.0)
    try:
        r = await cli.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": sym, "vs_currencies": vs, "include_24hr_change": "true"},
        )
        d = r.json()
        if sym not in d:
            return f"error: unknown symbol {sym}"
        price = d[sym][vs]
        chg = d[sym].get(f"{vs}_24h_change")
        chg_s = f" ({chg:+.2f}% 24h)" if chg is not None else ""
        return f"{sym} = {price} {vs.upper()}{chg_s}"
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"
    finally:
        if own:
            await cli.aclose()


async def _weather(args: dict[str, Any], *, client: httpx.AsyncClient | None = None) -> str:
    location = str(args.get("location", "Jakarta"))
    own = client is None
    cli = client or httpx.AsyncClient(timeout=15.0)
    try:
        g = await cli.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        )
        gd = g.json()
        if not gd.get("results"):
            return f"error: location {location!r} not found"
        loc = gd["results"][0]
        lat, lon, label = loc["latitude"], loc["longitude"], loc.get("name", location)
        w = await cli.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 1,
            },
        )
        wd = w.json()
        cur = wd.get("current", {})
        daily = wd.get("daily", {})
        hi = daily.get("temperature_2m_max", [None])[0]
        lo = daily.get("temperature_2m_min", [None])[0]
        rain = daily.get("precipitation_probability_max", [None])[0]
        return (
            f"{label}: now {cur.get('temperature_2m')}°C, RH {cur.get('relative_humidity_2m')}%, "
            f"wind {cur.get('wind_speed_10m')} km/h | today {lo}–{hi}°C, rain {rain}%"
        )
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"
    finally:
        if own:
            await cli.aclose()


async def _rss_top(args: dict[str, Any]) -> str:
    feed_url = str(args.get("feed_url", "")).strip()
    limit = int(args.get("limit", 5))
    if not feed_url:
        return "error: feed_url required"
    try:
        feed = feedparser.parse(feed_url)
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"
    if feed.bozo and not feed.entries:
        return f"error: cannot parse feed ({feed.bozo_exception})"
    items: list[str] = []
    for e in feed.entries[:limit]:
        title = e.get("title", "(no title)")
        link = e.get("link", "")
        items.append(f"- {title} [{link}]")
    return "\n".join(items) if items else "feed empty"


# ─── registry & dispatch ──────────────────────────────────────────────────────


REGISTRY: dict[str, Tool] = {
    "now": Tool(
        name="now",
        description="Get the current UTC datetime in ISO format. Use when the user asks about time, date, or schedules.",
        parameters={
            "type": "object",
            "properties": {"tz": {"type": "string", "description": "label only", "default": "UTC"}},
        },
        run=_now,
    ),
    "calc": Tool(
        name="calc",
        description="Evaluate a numeric expression. Supports +-*/, **, math functions (sin, log, sqrt, pi, e).",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
        run=_calc,
    ),
    "web_search": Tool(
        name="web_search",
        description="Search the web for a topic and return a short summary. Use when you need fresh public info.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        run=_web_search,
    ),
    "fetch_url": Tool(
        name="fetch_url",
        description="Fetch a URL and return cleaned text (max 3500 chars). Use to read articles or docs.",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
        run=_fetch_url,
    ),
    "crypto_price": Tool(
        name="crypto_price",
        description="Get current crypto price + 24h change from CoinGecko. Symbol is the coingecko id (e.g. 'bitcoin', 'ethereum').",
        parameters={
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "default": "bitcoin"},
                "vs": {"type": "string", "default": "usd"},
            },
            "required": ["symbol"],
        },
        run=_crypto_price,
    ),
    "weather": Tool(
        name="weather",
        description="Current weather + today's high/low for a city via Open-Meteo. Free, no key required.",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string", "default": "Jakarta"}},
            "required": ["location"],
        },
        run=_weather,
    ),
    "rss_top": Tool(
        name="rss_top",
        description="Fetch the top N items from an RSS/Atom feed.",
        parameters={
            "type": "object",
            "properties": {
                "feed_url": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["feed_url"],
        },
        run=_rss_top,
    ),
}


def specs(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Return OpenAI tool specs for the named tools (or all if None)."""
    keys = names or list(REGISTRY.keys())
    return [REGISTRY[k].spec() for k in keys if k in REGISTRY]


async def dispatch(name: str, raw_args: str | dict[str, Any]) -> str:
    """Run a tool by name with JSON-string or dict arguments."""
    if name not in REGISTRY:
        return f"error: unknown tool {name!r}"
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as e:
            return f"error: invalid json args ({e})"
    else:
        args = raw_args or {}
    try:
        return await REGISTRY[name].run(args)
    except Exception as e:  # noqa: BLE001
        return f"error: tool failed ({e})"
