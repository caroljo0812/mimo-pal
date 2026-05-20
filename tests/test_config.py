"""Tests for config defaults & env overrides."""

from __future__ import annotations

import pytest

from mimo_pal.config import Settings


def test_defaults() -> None:
    s = Settings.load()
    assert s.model == "XiaomiMiMo/MiMo-V2.5-Pro"
    assert s.locale == "id"
    assert s.location == "Jakarta"
    assert s.max_iters == 8
    assert s.temperature == pytest.approx(0.3)
    assert s.api_key == ""
    assert len(s.rss_feeds) >= 1
    assert s.base_url.startswith("https://")


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIMO_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("MIMO_API_KEY", "sk-xxx")
    monkeypatch.setenv("MIMO_MODEL", "custom/model")
    monkeypatch.setenv("MIMO_LOCALE", "en")
    monkeypatch.setenv("MIMO_LOCATION", "Bandung")
    monkeypatch.setenv("MIMO_MAX_ITERS", "3")
    monkeypatch.setenv("MIMO_TEMPERATURE", "0.7")
    monkeypatch.setenv("MIMO_RSS", "https://a.test/feed.xml , https://b.test/feed.xml")

    s = Settings.load()
    assert s.base_url == "https://example.test/v1"  # trailing slash stripped
    assert s.api_key == "sk-xxx"
    assert s.model == "custom/model"
    assert s.locale == "en"
    assert s.location == "Bandung"
    assert s.max_iters == 3
    assert s.temperature == pytest.approx(0.7)
    assert s.rss_feeds == ("https://a.test/feed.xml", "https://b.test/feed.xml")
