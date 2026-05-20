"""Runtime configuration loaded from environment with sensible defaults.

mimo-pal is provider-agnostic — point MIMO_BASE_URL at any OpenAI-compatible
endpoint (HuggingFace Inference, vLLM serving MiMo locally, OpenRouter, etc.)
and set MIMO_MODEL to the served model id.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    timeout: float
    max_iters: int
    temperature: float
    locale: str  # 'id' | 'en' — output language for briefs/journal
    location: str  # default city for weather (open-meteo geocoding)
    rss_feeds: tuple[str, ...]
    journal_path: str

    @classmethod
    def load(cls) -> Settings:
        feeds = os.getenv(
            "MIMO_RSS",
            "https://hnrss.org/frontpage,https://www.theverge.com/rss/index.xml",
        )
        return cls(
            base_url=os.getenv("MIMO_BASE_URL", "https://api.openrouter.ai/v1").rstrip("/"),
            api_key=os.getenv("MIMO_API_KEY", ""),
            model=os.getenv("MIMO_MODEL", "XiaomiMiMo/MiMo-V2.5-Pro"),
            timeout=float(os.getenv("MIMO_TIMEOUT", "60")),
            max_iters=int(os.getenv("MIMO_MAX_ITERS", "8")),
            temperature=float(os.getenv("MIMO_TEMPERATURE", "0.3")),
            locale=os.getenv("MIMO_LOCALE", "id"),
            location=os.getenv("MIMO_LOCATION", "Jakarta"),
            rss_feeds=tuple(f.strip() for f in feeds.split(",") if f.strip()),
            journal_path=os.getenv(
                "MIMO_JOURNAL_PATH",
                os.path.expanduser("~/.mimo-pal/journal.jsonl"),
            ),
        )
