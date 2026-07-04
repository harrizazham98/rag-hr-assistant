"""Tests for rag_engine.config."""

from __future__ import annotations

from rag_engine.config import EngineSettings, get_settings


def test_defaults_require_no_azure_setup():
    s = EngineSettings()
    assert s.secrets_backend == "env"
    assert s.enable_sso is False
    assert s.tenant_id is None


def test_defaults_match_app_expectations():
    s = EngineSettings()
    assert s.qdrant_persist_dir == "./vector_store_data"
    assert s.qdrant_collection == "hr_policy_documents"
    assert s.llm_main_model == "gemini-2.5-flash"
    assert s.llm_sub_model == "gemini-2.5-flash-lite"
    assert s.embed_model == "models/gemini-embedding-001"
    assert s.embed_batch_size == 100
    assert s.llm_temperature == 0.2
    assert s.retriever_top_k == 5
    assert s.memory_token_limit == 2048
    assert s.ticket_prefix == "HRBOT"
    assert "not available in the knowledge base" in s.out_of_scope_signal
    assert s.secondary_language == "ms"


def test_overrides_via_constructor_kwargs():
    s = EngineSettings(qdrant_collection="other", retriever_top_k=10, secondary_language="")
    assert s.qdrant_collection == "other"
    assert s.retriever_top_k == 10
    assert s.secondary_language == ""


def test_get_settings_returns_singleton(env_vars, clear_settings_cache):
    a = get_settings()
    b = get_settings()
    assert a is b


def test_keyvault_backend_requires_vault_url():
    from rag_engine.secrets import build_provider

    s = EngineSettings(secrets_backend="keyvault", key_vault_url=None)
    try:
        build_provider(s)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
