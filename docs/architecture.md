# Architecture

## Component diagram

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / Markdown source docs] -->|LlamaParse or SimpleDirectoryReader| B[MarkdownElementNodeParser]
        B --> C[Text nodes]
        B --> D[Table / object nodes]
        C --> E[(Qdrant vector store)]
        D --> F[(Docstore)]
    end

    subgraph Runtime
        U[User] --> UI[Streamlit chat UI]
        UI --> SSO{ENABLE_SSO?}
        SSO -->|yes| Entra[Entra ID + MS Graph\nrole enrichment]
        SSO -->|no| Manual[Manual demo profile]
        Entra --> Prompt[Role-scoped system prompt]
        Manual --> Prompt
        UI --> Router[Sub-LLM: language detect + translate]
        Router --> Retriever[RecursiveRetriever]
        Retriever --> E
        Retriever -->|resolves table refs| F
        Retriever --> ChatEngine[CondensePlusContextChatEngine]
        Prompt --> ChatEngine
        ChatEngine --> Main[Main LLM: Gemini]
        Main --> OOS{Out-of-scope signal?}
        OOS -->|yes| Escalate[Ticket ID + escalation form link]
        OOS -->|no| Answer[Grounded answer]
        Escalate --> UI
        Answer --> UI
        UI --> Feedback[Thumbs up/down]
        UI --> Logs[(JSONL: conversation + feedback + token metrics)]
    end
```

## A single chat turn, in order

1. **Identity.** In production, `st.login()` performs Entra ID SSO; a
   Microsoft Graph call then pulls the user's department and job-band
   directory attribute so the system prompt can scope the answer to their
   role. This blueprint ships that code path but defaults `ENABLE_SSO=false`
   so it runs without an Azure AD app registration — a sidebar form collects
   the same fields for the demo.
2. **Language routing.** The query is sent to a cheap/fast model
   (`gemini-2.5-flash-lite`) purely to detect language and translate
   non-English input to English for retrieval. This keeps the expensive
   model call limited to one pass over the real question.
3. **Retrieval.** A `RecursiveRetriever` wraps the base vector retriever.
   During ingestion, `MarkdownElementNodeParser` splits tables out of the
   surrounding prose into separate nodes stored in a docstore; the recursive
   retriever resolves references back to the full table content instead of
   returning a truncated snippet.
4. **Generation.** `CondensePlusContextChatEngine` folds retrieved context
   and conversation memory into one call to the main model
   (`gemini-2.5-flash`), constrained by a system prompt that (a) is scoped to
   the user's role and (b) instructs the model to emit an exact out-of-scope
   phrase when the answer isn't in the retrieved context — this phrase is
   the trigger for step 6.
5. **Translation back.** If the original query wasn't English, the answer is
   translated back before display, preserving HTML table formatting.
6. **Escalation.** A substring match on the out-of-scope phrase appends an
   escalation card with a pre-filled ticket ID (generated via a
   file-locked, year-scoped counter — safe under concurrent Streamlit
   sessions) and a link to a human-facing form.
7. **Observability.** Every turn logs the query, response, latency, and
   token counts (prompt/completion/embedding, via `TokenCountingHandler`) to
   a JSONL file; thumbs up/down feedback logs separately, joined by the same
   ticket ID.

## Why these choices

- **Qdrant in local file mode by default.** Zero infrastructure to run the
  demo; swapping to a hosted URL for multi-instance deployments is a
  one-line config change (`QDRANT_URL`), not a code change.
- **A `SecretsProvider` Protocol, not a hard Key Vault dependency.**
  Production fetches secrets from Azure Key Vault behind a managed identity;
  local dev and this public demo read the same names from environment
  variables. Same call sites, swappable backend — see
  [`rag_engine/secrets.py`](../rag_engine/secrets.py).
- **A second, cheaper LLM for routing.** Language detection/translation and
  (in the production system) query condensation don't need the flagship
  model's reasoning quality, so they're routed to `gemini-2.5-flash-lite`
  to cut per-turn cost without touching answer quality.
- **Table nodes as first-class citizens.** HR policy documents are full of
  entitlement tables (leave days by band, coverage limits by tier). Naively
  chunking a PDF flattens these into unreadable prose. Parsing tables into
  separate nodes and letting the retriever resolve them keeps the exact
  row/column structure intact in the final answer.
- **Signal-phrase escalation instead of a classifier.** Asking the same LLM
  call that generates the answer to also emit a fixed phrase when it can't
  answer is cheaper and more reliable in practice than a separate
  scope-classification model, and it's trivial to unit test as a substring
  match.
