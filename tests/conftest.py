"""Pytest fixtures shared across the test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@pytest.fixture(autouse=True)
def isolate_from_local_dotenv(tmp_path, monkeypatch):
    """Run every test from an empty directory.

    EngineSettings and EnvSecretsProvider both read a `.env` file from the
    current working directory. Without this, a developer's real local `.env`
    (e.g. containing a blank TENANT_ID=) would leak into config default
    assertions and make tests depend on machine-specific state.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def env_vars(monkeypatch):
    """Minimal valid environment for EngineSettings construction."""
    values = {
        "GOOGLE_API_KEY": "test-google-key",
    }
    for k, v in values.items():
        monkeypatch.setenv(k, v)
    return values


@pytest.fixture
def clear_settings_cache():
    """Clear the lru_cache on get_settings so test envs don't leak between cases."""
    from rag_engine.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
