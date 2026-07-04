"""
Streamlit chat UI for the RAG assistant.

Demonstrates, end-to-end, the pattern the production system is built on:
    - optional Microsoft Entra ID SSO + Graph-based role enrichment
      (falls back to a manual sidebar profile for local demos)
    - a persistent chat engine over a recursive retriever, so table objects
      pulled out during ingestion are resolved back to their full content
    - a cheap "sub" LLM used as a router: detect language, translate,
      and (elsewhere) condense follow-up questions -- keeps the expensive
      model call limited to the final answer
    - out-of-scope detection via a signal phrase in the system prompt,
      with an escalation form + auto-generated ticket ID
    - thumbs up/down feedback and per-turn token/latency metrics logged
      to JSONL for later analysis
"""

from __future__ import annotations

import datetime
import json
import logging
import logging.handlers
import os
import time

import streamlit as st
from filelock import FileLock
from google.api_core.exceptions import ResourceExhausted
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.llms import ChatMessage
from llama_index.core.memory import Memory
from llama_index.core.retrievers import RecursiveRetriever
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client

from rag_engine.config import get_settings
from rag_engine.secrets import get_secrets

settings = get_settings()
secrets = get_secrets()

st.set_page_config(
    page_title=f"{settings.company_name} {settings.assistant_name}",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Identity: real SSO in production, manual profile for the local demo
# --------------------------------------------------------------------------
def resolve_user_profile() -> dict:
    """Returns {name, department, job_band}.

    In production (ENABLE_SSO=true) this calls `st.login()` (Entra ID via
    Streamlit's native OIDC support) and enriches with a Microsoft Graph
    lookup of the signed-in user's department / job-band extension
    attribute -- that's what powers role-scoped answers. Wiring an actual
    Azure AD app registration is out of scope for this public blueprint,
    so SSO is off by default and the sidebar collects the same fields
    manually instead.
    """
    if settings.enable_sso:
        if not st.user.is_logged_in:
            st.button("Log in with Microsoft 365", on_click=st.login, type="primary")
            st.stop()
        name = st.user.name
        # Production pulls department / job_band from Graph's
        # onPremisesExtensionAttributes via an authenticated /me call here.
        department = st.session_state.get("department", "Unknown")
        job_band = st.session_state.get("job_band", "Unknown")
        return {"name": name, "department": department, "job_band": job_band}

    with st.sidebar:
        st.subheader("Demo profile")
        st.caption("Stands in for the Entra ID + Graph lookup used in production.")
        name = st.text_input("Name", value="Jordan Lee")
        department = st.text_input("Department", value="Engineering")
        job_band = st.text_input("Job band", value="M2") if settings.enable_role_aware_answers else "N/A"
    return {"name": name, "department": department, "job_band": job_band}


user = resolve_user_profile()


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource
def get_qdrant_client():
    return qdrant_client.QdrantClient(path=settings.qdrant_persist_dir)


@st.cache_resource
def load_models():
    token_counter = TokenCountingHandler()
    Settings.callback_manager = CallbackManager([token_counter])

    llm_sub = GoogleGenAI(model=settings.llm_sub_model, api_key=secrets.google_api_key, temperature=settings.llm_temperature)
    embed_model = GoogleGenAIEmbedding(
        model_name=settings.embed_model, embed_batch_size=settings.embed_batch_size, api_key=secrets.google_api_key
    )
    llm = GoogleGenAI(model=settings.llm_main_model, api_key=secrets.google_api_key, temperature=settings.llm_temperature)

    Settings.embed_model = embed_model
    Settings.llm = llm
    return llm, embed_model, llm_sub, token_counter


@st.cache_resource
def setup_chat_logger(logger_name: str, jsonl_file_name: str):
    log_dir = os.getenv("LOG_DIR", "./chat_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, jsonl_file_name)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


@st.cache_resource
def load_index(_client, _embed_model):
    vector_store = QdrantVectorStore(client=_client, collection_name=settings.qdrant_collection)
    return vector_store, VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=_embed_model)


qdrant = get_qdrant_client()
llm, embed_model, llm_sub, token_counter = load_models()
vector_store, index = load_index(qdrant, embed_model)
chat_logger_main = setup_chat_logger("chat_logger", "conversation_live.jsonl")
chat_logger_feedback = setup_chat_logger("feedback_logger", "feedback.jsonl")


# --------------------------------------------------------------------------
# Escalation ticketing
# --------------------------------------------------------------------------
def generate_ticket_id() -> str:
    current_year = datetime.datetime.now().strftime("%y")
    settings.counter_file.parent.mkdir(parents=True, exist_ok=True)

    with FileLock(str(settings.lock_file)):
        if settings.counter_file.exists():
            data = json.loads(settings.counter_file.read_text())
        else:
            data = {"year": None, "count": 0}

        if data["year"] != current_year:
            data = {"year": current_year, "count": 0}
        data["count"] += 1
        settings.counter_file.write_text(json.dumps(data))

    return f"{settings.ticket_prefix}{current_year}-{data['count']:04d}"


def inject_escalation_link(response_text: str, query_id: str, question: str) -> str:
    if settings.out_of_scope_signal not in response_text or not settings.escalation_form_url:
        return response_text

    url = f"{settings.escalation_form_url}&{settings.escalation_ref_param}={query_id}&{settings.escalation_question_param}={question}"
    return response_text + f"""
<br>
<div style="border:1px solid #d0d7e2;border-left:4px solid #1E3A8A;border-radius:8px;
    padding:16px 20px;background-color:#f0f4ff;margin-top:12px;font-family:sans-serif;">
    <p style="margin:0 0 6px 0;font-weight:600;color:#1E3A8A;font-size:15px;">Submit a Query</p>
    <p style="margin:0 0 4px 0;color:#444;font-size:14px;">
        This topic isn't covered in the current knowledge base. Submit your question directly to the team.
    </p>
    <p style="margin:0 0 14px 0;color:#888;font-size:12px;">Reference ID: <code>{query_id}</code></p>
    <a href="{url}" target="_blank" style="display:inline-block;background-color:#1E3A8A;color:white;
        padding:9px 20px;border-radius:6px;text-decoration:none;font-size:14px;font-weight:500;">
        Open Query Form &rarr;
    </a>
</div>
"""


# --------------------------------------------------------------------------
# System prompt: role-scoped, strictly-grounded, out-of-scope aware
# --------------------------------------------------------------------------
SYSTEM_PROMPT = f"""
You are {settings.assistant_name}, an expert HR assistant for {settings.company_name}, powered by a
Retrieval-Augmented Generation (RAG) system. Answer strictly from the retrieved context below --
never from outside knowledge.

USER'S INFORMATION
NAME: "{user['name']}"
Department: "{user['department']}"
Job Band: "{user['job_band']}"

RESPONSE RULES
- For broad questions, summarize all applicable policy sections for the user's role.
- For specific questions, return only the relevant section -- don't pad with unrelated policy.
- If retrieved context contains a JSON array of objects, render it as a Markdown table instead
  of raw JSON.
- Merge content from multiple retrieved chunks into one coherent answer when needed.
- If the answer is not in the retrieved context, respond with exactly:
  "I'm sorry, the information for this query is {settings.out_of_scope_signal}."
- Chat history establishes intent only; the retrieved context is always the source of truth for facts.
"""

if "messages" not in st.session_state:
    st.session_state.messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="assistant", content=f"Hi {user['name']}! How can I help you today?"),
    ]

id_unique = generate_ticket_id()

vector_retriever = index.as_retriever(similarity_top_k=settings.retriever_top_k)
storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=settings.qdrant_persist_dir)
recursive_retriever = RecursiveRetriever(
    "vector",
    retriever_dict={"vector": vector_retriever},
    node_dict=storage_context.docstore.docs,
)

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = CondensePlusContextChatEngine.from_defaults(
        retriever=recursive_retriever,
        llm=llm,
        memory=Memory.from_defaults(token_limit=settings.memory_token_limit),
        system_prompt=SYSTEM_PROMPT,
    )


# --------------------------------------------------------------------------
# Bilingual routing (cheap sub-LLM as a language router)
# --------------------------------------------------------------------------
@st.cache_data
def detect_and_translate(query: str) -> tuple[str, str]:
    """Returns (original_language_code, english_retrieval_query)."""
    if not settings.secondary_language:
        return "en", query

    prompt = f"""
        Detect the language of the user's query.
        - If English, respond with: en|{{query}}
        - If it is the language with ISO code "{settings.secondary_language}",
          translate it to English and respond with: {settings.secondary_language}|[translated English query]

        Query: {query}
        Response:
        """
    try:
        response = llm_sub.complete(prompt).text.strip()
        lang, _, translated = response.partition("|")
        if lang in ("en", settings.secondary_language) and translated:
            return lang, translated
    except Exception:
        pass
    return "en", query


def log_interaction(logger, **fields) -> None:
    try:
        logger.info(json.dumps(fields))
    except Exception as exc:
        st.warning(f"Failed to log interaction: {exc}")


def log_feedback() -> None:
    feedback_value = st.session_state.chat_feedback
    if feedback_value is None:
        return
    log_interaction(
        chat_logger_feedback,
        id=id_unique,
        user_name=user["name"],
        user_query=st.session_state.user_query,
        assistant_response=st.session_state.assistant_response_content,
        query_time=st.session_state.query_time,
        feedback=feedback_value,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    st.session_state.feedback_logged = True


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"**{settings.assistant_name}** for {settings.company_name}")
    if settings.support_contact_url:
        with st.expander("Contact support"):
            st.markdown(f"Log a ticket at: {settings.support_contact_url}")

st.title(f"💬 {settings.assistant_name} -- Your {settings.company_name} HR Assistant")
st.markdown("---")

if st.button("Start new chat"):
    st.session_state.clear()
    st.rerun()

for message in st.session_state.messages:
    if message.role in ("assistant", "user"):
        with st.chat_message(message.role):
            st.markdown(message.content, unsafe_allow_html=True)

if user_query := st.chat_input("Ask something..."):
    st.session_state.messages.append(ChatMessage(role="user", content=user_query))
    with st.chat_message("user"):
        st.write(user_query)

    with st.spinner("Checking language..."):
        original_lang, retrieval_query = detect_and_translate(user_query)
        if original_lang != "en":
            st.caption(f"Translated query to: {retrieval_query}")

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start_time = time.time()
            try:
                response = st.session_state.chat_engine.chat(retrieval_query)
                assistant_response_content = str(response)
            except ResourceExhausted:
                assistant_response_content = "The assistant is temporarily over capacity -- please try again shortly."
                response = None
            except Exception as exc:
                assistant_response_content = f"Something went wrong answering that: {exc}"
                response = None

            if original_lang != "en" and response is not None:
                with st.spinner("Translating response..."):
                    translate_prompt = (
                        f"Translate the following English text to the language with ISO code "
                        f"'{original_lang}'. Preserve any HTML table formatting exactly.\n\n"
                        f"Text: {assistant_response_content}"
                    )
                    assistant_response_content = llm_sub.complete(translate_prompt).text.strip()

            assistant_response_content = inject_escalation_link(assistant_response_content, id_unique, user_query)
            st.markdown(assistant_response_content, unsafe_allow_html=True)

            query_time = round(time.time() - start_time, 2)
            st.caption(f"Processed in {query_time}s")

            metrics = {
                "latency": query_time,
                "prompt_tokens": token_counter.prompt_llm_token_count,
                "completion_tokens": token_counter.completion_llm_token_count,
                "total_tokens": token_counter.total_llm_token_count,
                "embedding_tokens": token_counter.total_embedding_token_count,
            }
            token_counter.reset_counts()

    st.session_state.messages.append(ChatMessage(role="assistant", content=assistant_response_content))
    st.session_state.user_query = user_query
    st.session_state.assistant_response_content = assistant_response_content
    st.session_state.query_time = query_time
    st.session_state.feedback_logged = False

    log_interaction(
        chat_logger_main,
        id=id_unique,
        user_name=user["name"],
        department=user["department"],
        job_band=user["job_band"],
        user_query=user_query,
        assistant_response=assistant_response_content,
        query_time=query_time,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **metrics,
    )

    if not st.session_state.feedback_logged:
        st.feedback("thumbs", key="chat_feedback", on_change=log_feedback)

    if response is not None and response.source_nodes:
        with st.expander("Retrieved context"):
            for i, node in enumerate(response.source_nodes):
                st.markdown(f"**Match {i + 1} (score: {node.score:.2f}):**\n\n```\n{node.text}\n```")
