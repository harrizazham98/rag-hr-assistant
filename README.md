# AskHR — Enterprise RAG Assistant (Architecture Blueprint)

A retrieval-augmented HR assistant: ask policy questions in plain language
(English or Malay), get answers grounded in the company handbook and scoped
to your role, with automatic hand-off to a human when the knowledge base
doesn't cover the question.

> **What this repo is.** A generalized, sanitized blueprint extracted from a
> production RAG chatbot I designed and built for internal HR use at my
> company. All company-specific data, credentials, and branding have been
> removed and replaced with a fictional company ("Acme Corp") and synthetic
> HR documents in [`sample_data/`](sample_data/). The architecture, code
> patterns, and feature set here are representative of the real,
> currently-deployed system.
>
> This repo is shared as **proof of work for portfolio purposes** — the code
> is viewable but not licensed for reuse. See [License](#license).

## Screenshot

![AskHR chat UI showing the demo profile sidebar and a fresh conversation](docs/app_sample.png)

## Why this exists

Most "RAG chatbot" demos stop at "embed some PDFs, ask a question." Running
one against a real employee base surfaces problems a toy demo never hits:
answers that need to differ by job level, non-English queries, questions the
knowledge base genuinely can't answer, and needing to know *whether the
thing is actually working* in production. This blueprint is the shape that
emerged from solving those problems, not a tutorial architecture.

## Features

- **Role-aware answers** — the system prompt is scoped to the signed-in
  user's department and job band (via Microsoft Graph in production), so
  "what's my leave entitlement" returns the entitlement for *that* person's
  band, not a generic dump of every tier.
- **Bilingual by default** — queries are language-detected and routed
  through a cheap model for translation before retrieval, then the answer is
  translated back, with table formatting preserved.
- **Table-aware ingestion** — HR documents live and die by entitlement
  tables. Ingestion parses tables into first-class nodes (via LlamaParse for
  PDFs, or directly for Markdown) instead of flattening them into
  unreadable prose, and a recursive retriever resolves references back to
  the full table at answer time.
- **Human escalation, not a dead end** — when the retrieved context can't
  answer a question, the assistant says so via a detectable signal phrase,
  and the UI appends a pre-filled ticket link with an auto-generated,
  concurrency-safe ticket ID.
- **Feedback + observability built in** — every turn logs latency and
  token counts (prompt/completion/embedding) to JSONL; thumbs up/down
  feedback logs separately, joined by the same ticket ID, so answer quality
  is measurable, not assumed.
- **Swappable secrets backend** — a `SecretsProvider` Protocol means the
  same engine code reads API keys from plain environment variables locally
  and from Azure Key Vault (behind a managed identity) in production,
  without an `if environment == "prod"` anywhere in the business logic.
- **Runs with zero cloud setup** — SSO and Key Vault are real, implemented
  code paths (see [`app/app.py`](app/app.py)) but are off by default; the
  demo runs against local Qdrant + Google Gemini + a manual profile picker.

See [`docs/architecture.md`](docs/architecture.md) for a full request-flow
diagram and the reasoning behind each design choice.

## Tech stack

| Layer | Choice |
| :--- | :--- |
| Orchestration | [LlamaIndex](https://www.llamaindex.ai/) |
| LLM + embeddings | Google Gemini (`gemini-2.5-flash`, `gemini-embedding-001`) |
| Vector store | [Qdrant](https://qdrant.tech/) (local file mode or hosted) |
| PDF parsing | [LlamaParse](https://cloud.llamaindex.ai/) (optional) |
| UI | [Streamlit](https://streamlit.io/) |
| Auth (optional) | Microsoft Entra ID + MS Graph |
| Secrets (optional) | Azure Key Vault |
| Config | Pydantic Settings |

## Repo structure

```
rag_engine/         Reusable config + secrets abstraction (channel-agnostic)
ingestion/          Build / update / delete / list documents in the vector store
app/                Streamlit chat UI
sample_data/        Synthetic Acme Corp HR policy docs (Markdown)
docs/                Architecture notes + diagram
tests/               Unit tests for the config/secrets layer
```

## Quickstart

Requires Python 3.10+ and a [Google AI Studio API key](https://aistudio.google.com/apikey).

```bash
git clone <this-repo>
cd rag-hr-assistant-blueprint
python -m venv .venv && source .venv/bin/activate
pip install -e .

cp .env.example .env
# edit .env and set GOOGLE_API_KEY

python ingestion/build_vector_db.py     # indexes sample_data/*.md
streamlit run app/app.py
```

Open the local URL Streamlit prints, fill in the demo profile in the
sidebar, and ask something like *"How many annual leave days do I get?"* or
*"Berapa hari cuti tahunan saya?"*.

### Optional: PDF ingestion

Drop PDFs into `sample_data/` and set `LLAMAPARSE_API_KEY` in `.env` — the
ingestion script picks them up automatically alongside the Markdown files.

### Optional: production auth pattern

Set `ENABLE_SSO=true`, `SECRETS_BACKEND=keyvault`, and the `TENANT_ID` /
`CLIENT_ID` / `CLIENT_SECRET` / `KEY_VAULT_URL` variables to exercise the
Entra ID + Key Vault code path. This requires an actual Azure AD app
registration and is not needed to run the demo.

## Running tests

```bash
pip install -e ".[test]"
pytest
```

## What's intentionally not included

This is an architecture blueprint, not a fork of the production system:
real HR documents, the company's actual role-band structure, internal
URLs, branding, and all credentials have been removed or replaced with
synthetic equivalents. Where a feature (SSO, Key Vault) needs real
infrastructure to run, the code path is implemented but disabled by
default rather than faked.

## License

All rights reserved — published for portfolio/demonstration purposes only.
See [LICENSE](LICENSE); this is not an open-source license and does not
grant permission to reuse, copy, or redistribute the code.
