"""Runtime configuration for the RAG engine.

Settings are loaded from environment variables (or a `.env` file in the
working directory) via Pydantic Settings. Everything needed to run the
demo end-to-end has a sane default; production deployments override via
environment variables or a secrets manager.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineSettings(BaseSettings):
    """Process-wide configuration.

    Construct without arguments to read from the environment. Pass keyword
    arguments to override individual values in tests.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # --- Branding / prompt personalization ---
    company_name: str = Field("Acme Corp", alias="COMPANY_NAME")
    assistant_name: str = Field("AskHR", alias="ASSISTANT_NAME")

    # --- Secrets backend ---
    # "env"      -> read API keys straight from environment variables (default,
    #               zero external dependencies, good for local dev / demos).
    # "keyvault" -> fetch API keys from Azure Key Vault at startup (production
    #               pattern used in the real deployment this blueprint is based on).
    secrets_backend: Literal["env", "keyvault"] = Field("env", alias="SECRETS_BACKEND")

    # --- Single sign-on (Microsoft Entra ID) ---
    # Disabled by default so the demo runs without an Azure AD app registration.
    enable_sso: bool = Field(False, alias="ENABLE_SSO")
    tenant_id: Optional[str] = Field(None, alias="TENANT_ID")
    client_id: Optional[str] = Field(None, alias="CLIENT_ID")
    client_secret: Optional[str] = Field(None, alias="CLIENT_SECRET")
    key_vault_url: Optional[str] = Field(None, alias="KEY_VAULT_URL")

    # --- Role-aware answers via Microsoft Graph directory attributes ---
    # When enabled, the app looks up the signed-in user's department/job band
    # from Graph and injects it into the system prompt so answers can be
    # scoped to the reader's role. Requires enable_sso=True.
    enable_role_aware_answers: bool = Field(False, alias="ENABLE_ROLE_AWARE_ANSWERS")

    # --- Qdrant vector store ---
    # Local file-backed mode by default; point qdrant_url at a hosted/self-hosted
    # instance for multi-process / multi-replica deployments.
    qdrant_persist_dir: str = Field("./vector_store_data", alias="QDRANT_PERSIST_DIR")
    qdrant_collection: str = Field("hr_policy_documents", alias="QDRANT_COLLECTION")
    qdrant_url: Optional[str] = Field(None, alias="QDRANT_URL")

    # --- Gemini models ---
    # A cheaper/faster model handles language routing and translation so the
    # bigger model is reserved for the actual answer generation.
    llm_main_model: str = Field("gemini-2.5-flash", alias="LLM_MAIN_MODEL")
    llm_sub_model: str = Field("gemini-2.5-flash-lite", alias="LLM_SUB_MODEL")
    embed_model: str = Field("models/gemini-embedding-001", alias="EMBED_MODEL")
    embed_batch_size: int = Field(100, alias="EMBED_BATCH_SIZE")
    llm_temperature: float = Field(0.2, alias="LLM_TEMPERATURE")
    retriever_top_k: int = Field(5, alias="RETRIEVER_TOP_K")
    memory_token_limit: int = Field(2048, alias="MEMORY_TOKEN_LIMIT")

    # --- Bilingual support ---
    # Secondary language the assistant auto-detects and translates to/from.
    # Set to "" to disable translation and run English-only.
    secondary_language: str = Field("ms", alias="SECONDARY_LANGUAGE")

    # --- Escalation ticketing (file-locked counter; swap for Postgres/Redis
    # in a multi-instance deployment) ---
    counter_file: Path = Field(Path("./chat_logs/ticket_counter.json"), alias="COUNTER_FILE")
    lock_file: Path = Field(Path("./chat_logs/ticket_counter.lock"), alias="LOCK_FILE")
    ticket_prefix: str = Field("HRBOT", alias="TICKET_PREFIX")

    # --- Out-of-scope escalation (hand off to a human via a web form) ---
    # Leave escalation_form_url unset to disable the escalation card entirely.
    escalation_form_url: Optional[str] = Field(None, alias="ESCALATION_FORM_URL")
    escalation_ref_param: str = Field("ref", alias="ESCALATION_REF_PARAM")
    escalation_question_param: str = Field("q", alias="ESCALATION_QUESTION_PARAM")
    support_contact_url: Optional[str] = Field(None, alias="SUPPORT_CONTACT_URL")

    # The exact phrase the system prompt instructs the LLM to emit when an
    # answer is not in the knowledge base. Detection is a substring match.
    out_of_scope_signal: str = Field(
        "not available in the knowledge base",
        alias="OUT_OF_SCOPE_SIGNAL",
    )


@lru_cache(maxsize=1)
def get_settings() -> EngineSettings:
    """Return the process-wide settings singleton (memoised)."""
    return EngineSettings()
