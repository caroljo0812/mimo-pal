"""Journal command: append entry, run MiMo reflection, extract action items."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from .llm import LLMClient


@dataclass
class JournalEntry:
    timestamp: str
    text: str
    mood: str | None
    tags: list[str]
    reflection: str = ""
    actions: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SYSTEM_JOURNAL_ID = (
    "Kamu coach harian yang empatik tapi to-the-point. "
    "Baca entri jurnal user, lalu balas dalam JSON murni dengan dua field: "
    '"reflection" (3-4 kalimat ringkas, validasi perasaan + 1 reframe / insight) dan '
    '"actions" (array string, 1-3 action item konkret untuk besok, kata kerja di depan, max 12 kata). '
    "Bahasa Indonesia santai, tanpa emoji, tanpa basa-basi. Output HANYA JSON valid."
)

SYSTEM_JOURNAL_EN = (
    "You are an empathetic but direct daily coach. "
    "Read the user's journal entry and reply in pure JSON with two fields: "
    '"reflection" (3-4 short sentences, validate then 1 reframe/insight) and '
    '"actions" (array of strings, 1-3 concrete action items for tomorrow, verb-first, max 12 words each). '
    "Plain English, no emoji, no filler. Output JSON only."
)


def _parse_json_lenient(text: str) -> dict[str, Any]:
    """Extract first JSON object from text, tolerating ```json fences and prose."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {"reflection": text.strip(), "actions": []}
    chunk = s[start : end + 1]
    try:
        return json.loads(chunk)
    except json.JSONDecodeError:
        return {"reflection": text.strip(), "actions": []}


async def reflect(
    llm: LLMClient,
    text: str,
    *,
    mood: str | None = None,
    locale: str = "id",
    temperature: float = 0.4,
) -> tuple[str, list[str]]:
    system = SYSTEM_JOURNAL_ID if locale == "id" else SYSTEM_JOURNAL_EN
    user_payload = text if mood is None else f"Mood: {mood}\n\n{text}"
    msg = await llm.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_payload},
        ],
        temperature=temperature,
        max_tokens=600,
    )
    parsed = _parse_json_lenient(msg.get("content", ""))
    reflection = str(parsed.get("reflection", "")).strip()
    actions_raw = parsed.get("actions") or []
    actions = [str(a).strip() for a in actions_raw if str(a).strip()]
    return reflection, actions


def append_entry(path: str, entry: JournalEntry) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")


def make_entry(text: str, mood: str | None, tags: list[str]) -> JournalEntry:
    return JournalEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        text=text,
        mood=mood,
        tags=tags,
    )
