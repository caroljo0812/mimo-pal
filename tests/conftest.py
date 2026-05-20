"""Test fixtures shared across tests."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip MIMO_* env vars so config defaults are deterministic per test."""
    for k in list(os.environ.keys()):
        if k.startswith("MIMO_"):
            monkeypatch.delenv(k, raising=False)
