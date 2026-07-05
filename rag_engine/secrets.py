"""Secret retrieval, decoupled from where the secrets actually live.

The engine needs up to three API keys: the LLM/embedding provider key, the
vector store API key (only for hosted Qdrant), and the document-parsing
provider key (only if PDF ingestion via LlamaParse is used). Retrieval is
wrapped behind a `SecretsProvider` Protocol so the same engine code can run
against a plain `.env` file locally or Azure Key Vault in production,
and so tests can inject an in-memory fake instead of hitting either.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Protocol

from rag_engine.config import EngineSettings, get_settings


@dataclass(frozen=True)
class Secrets:
    """All secret values the engine might need. Immutable for the process lifetime."""

    google_api_key: str
    qdrant_api_key: Optional[str] = None
    llamaparse_api_key: Optional[str] = None
    qdrant_url: Optional[str] = None


class SecretsProvider(Protocol):
    """Minimal interface a secrets backend must implement."""

    def get(self, name: str, required: bool = True) -> Optional[str]: ...


class EnvSecretsProvider:
    """Local-dev provider — reads straight from environment variables / `.env`."""

    def __init__(self) -> None:
        from dotenv import load_dotenv

        # Populates os.environ from a .env file in the working directory, if
        # present, without overriding variables already set in the shell.
        load_dotenv()

    def get(self, name: str, required: bool = True) -> Optional[str]:
        value = os.getenv(name)
        if required and not value:
            raise RuntimeError(f"Missing required secret '{name}' in environment")
        return value


class KeyVaultSecretsProvider:
    """Production provider backed by `azure-keyvault-secrets`.

    Imports the Azure SDK lazily so it's not a hard dependency for anyone
    running the engine with `secrets_backend="env"`.
    """

    def __init__(self, vault_url: str, settings: EngineSettings) -> None:
        from azure.identity import ClientSecretCredential
        from azure.keyvault.secrets import SecretClient

        credential = ClientSecretCredential(
            tenant_id=settings.tenant_id,
            client_id=settings.client_id,
            client_secret=settings.client_secret,
        )
        self._client = SecretClient(vault_url=vault_url, credential=credential)

    def get(self, name: str, required: bool = True) -> Optional[str]:
        try:
            return self._client.get_secret(name).value
        except Exception:
            if required:
                raise
            return None


def build_provider(settings: EngineSettings) -> SecretsProvider:
    if settings.secrets_backend == "keyvault":
        if not settings.key_vault_url:
            raise RuntimeError("SECRETS_BACKEND=keyvault requires KEY_VAULT_URL to be set")
        return KeyVaultSecretsProvider(settings.key_vault_url, settings)
    return EnvSecretsProvider()


def load_secrets(provider: SecretsProvider) -> Secrets:
    """Fetch every secret the engine might need in one place.

    Only the LLM/embedding key is required; the others are optional so the
    demo runs with local Qdrant + markdown ingestion and no paid PDF-parsing
    API key.
    """
    return Secrets(
        google_api_key=provider.get("GOOGLE_API_KEY", required=True),
        qdrant_api_key=provider.get("QDRANT_API_KEY", required=False),
        llamaparse_api_key=provider.get("LLAMAPARSE_API_KEY", required=False),
        qdrant_url=provider.get("QDRANT_URL", required=False),
    )


@lru_cache(maxsize=1)
def get_secrets() -> Secrets:
    """Production entry point — lazy-build the configured provider and fetch once."""
    settings = get_settings()
    provider = build_provider(settings)
    return load_secrets(provider)
