"""Morning brief command: fan out to RSS / weather / crypto / time tools, then ask MiMo to synthesize."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from .config import Settings
from .llm import LLMClient
from .tools import dispatch


@dataclass
class BriefData:
    now: str
    weather: str
    crypto: list[tuple[str, str]]
    headlines: list[tuple[str, str]]


async def collect(settings: Settings, *, coins: list[str], feed_limit: int = 5) -> BriefData:
    now_t = dispatch("now", {})
    weather_t = dispatch("weather", {"location": settings.location})
    crypto_ts = [dispatch("crypto_price", {"symbol": c}) for c in coins]
    feed_ts = [dispatch("rss_top", {"feed_url": f, "limit": feed_limit}) for f in settings.rss_feeds]

    now_s, weather_s, *rest = await asyncio.gather(now_t, weather_t, *crypto_ts, *feed_ts)
    crypto_results = rest[: len(coins)]
    feed_results = rest[len(coins) :]

    return BriefData(
        now=now_s,
        weather=weather_s,
        crypto=list(zip(coins, crypto_results, strict=False)),
        headlines=list(zip(settings.rss_feeds, feed_results, strict=False)),
    )


def render_raw(data: BriefData, locale: str = "id") -> str:
    lines = [
        f"# {'Morning Brief' if locale == 'en' else 'Brief Pagi'}",
        "",
        f"**Time:** {data.now}",
        f"**Weather:** {data.weather}",
        "",
        "**Crypto:**",
        *(f"- {sym}: {res}" for sym, res in data.crypto),
        "",
        "**Headlines:**",
    ]
    for feed_url, items in data.headlines:
        lines.append(f"\n*{feed_url}*")
        lines.append(items)
    return "\n".join(lines)


SYSTEM_BRIEF_ID = (
    "Kamu asisten harian. Ringkas data input jadi brief pagi singkat dalam Bahasa Indonesia. "
    "Format: 1 kalimat pembuka konteks (waktu+cuaca), 2-3 bullet headline penting (singkat, tanpa link), "
    "1 bullet ringkas crypto (naik/turun, 1 angka per koin), dan 1 kalimat 'fokus hari ini' dari headline paling actionable. "
    "Total max 120 kata. Tanpa emoji. Tanpa basa-basi."
)

SYSTEM_BRIEF_EN = (
    "You are a daily assistant. Condense the input data into a short morning brief in English. "
    "Format: 1 opening line (time+weather), 2-3 short headline bullets (no links), "
    "1 crypto bullet (up/down, one number per coin), and 1 'focus today' line from the most actionable headline. "
    "Max 120 words. No emoji. No filler."
)


async def synthesize(
    llm: LLMClient,
    data: BriefData,
    locale: str = "id",
    temperature: float = 0.3,
) -> str:
    system = SYSTEM_BRIEF_ID if locale == "id" else SYSTEM_BRIEF_EN
    raw = render_raw(data, locale)
    msg = await llm.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": raw},
        ],
        temperature=temperature,
        max_tokens=600,
    )
    return msg.get("content", "").strip()
