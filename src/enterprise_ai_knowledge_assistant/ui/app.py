"""Streamlit frontend for Enterprise AI Knowledge Assistant."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from enterprise_ai_knowledge_assistant.ui.client import KnowledgeAPIClient  # noqa: E402

_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.jpg"

st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

_LAYOUT_CSS = """
<style>
/* Reduce top padding so fixed nav sits cleanly near the top */
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 1.5rem;
}

/* Keep the 3-option navigation bar pinned at the top while scrolling */
div[data-testid="stVerticalBlock"] > div:has(#top-nav-anchor) {
    position: sticky;
    top: 2.8rem;
    z-index: 95;
    background-color: var(--background-color);
    padding-top: 0.4rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
}

/* Keep Streamlit's native bottom bar aligned strictly to the main panel */
div[data-testid="stBottom"] {
    position: sticky;
    bottom: 0;
    left: auto;
    right: auto;
    width: 100%;
    z-index: 90;
    background-color: var(--background-color);
    padding-top: 0.4rem;
    padding-bottom: 0.75rem;
}
</style>
"""


def _init_state() -> None:
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = f"ui-{uuid.uuid4().hex[:10]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _read_config(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except (FileNotFoundError, KeyError, RuntimeError):
        return os.getenv(key, default).strip()
    return os.getenv(key, default).strip()


def _get_client() -> KnowledgeAPIClient:
    base_url = _read_config("API_BASE_URL", "http://127.0.0.1:8000")
    api_key = _read_config("API_KEY", "") or None
    return KnowledgeAPIClient(base_url=base_url, api_key=api_key)


def _render_sidebar(client: KnowledgeAPIClient) -> tuple[dict[str, Any], int]:
    if _LOGO_PATH.exists():
        col_logo, col_title = st.sidebar.columns([1, 2.8], vertical_alignment="center")
        col_logo.image(str(_LOGO_PATH), width=56)
        col_title.markdown("### Enterprise AI\nAssistant")
    else:
        st.sidebar.title("Enterprise AI Assistant")
    st.sidebar.caption("Grounded RAG with citations & safety guards")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Retrieval Filters")
    dept_filter = st.sidebar.text_input(
        "Department filter",
        placeholder="e.g. security, engineering",
    )
    cat_filter = st.sidebar.text_input("Category filter", placeholder="e.g. policy, playbook")
    file_type_filter = st.sidebar.selectbox(
        "File type filter",
        options=["All", ".pdf", ".docx", ".md", ".txt"],
    )
    top_k = st.sidebar.slider("Top-K chunks", min_value=1, max_value=10, value=4)

    filters: dict[str, Any] = {}
    if dept_filter.strip():
        filters["department"] = dept_filter.strip()
    if cat_filter.strip():
        filters["category"] = cat_filter.strip()
    if file_type_filter != "All":
        filters["file_type"] = file_type_filter

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Conversation: `{st.session_state.conversation_id}`")
    if st.sidebar.button("New Conversation", use_container_width=True):
        try:
            client.clear_conversation(st.session_state.conversation_id)
        except httpx.HTTPError:
            pass
        st.session_state.conversation_id = f"ui-{uuid.uuid4().hex[:10]}"
        st.session_state.messages = []
        st.rerun()

    st.sidebar.markdown("---")
    try:
        health = client.health()
        status_icon = "🟢" if health["status"] == "healthy" else "🟡"
        st.sidebar.markdown(
            f"{status_icon} **API:** `{health['status']}`  \n"
            f"**LLM:** `{health['llm_provider']}` / `{health['llm_model']}`  \n"
            f"**Embeddings:** `{health['embedding_provider']}`  \n"
            f"**Indexed:** {health['indexed_documents']} docs · {health['indexed_chunks']} chunks"
        )
    except httpx.HTTPError as exc:
        st.sidebar.error(f"API unreachable: {exc}")

    return filters, top_k


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Source References ({len(citations)})", expanded=False):
        for cite in citations:
            loc = (
                f"Page {cite['page']}"
                if cite.get("page") is not None
                else cite.get("section") or "Document"
            )
            st.markdown(
                f"**[{cite['citation_id']}] {cite['filename']}** — `{loc}` "
                f"(score: `{cite['score']:.3f}` · chunk: `{cite['chunk_id']}`)"
            )
            st.caption(cite["snippet"])


def _render_message_badges(meta: dict[str, Any]) -> None:
    usage = meta.get("token_usage", {})
    badges = []
    if meta.get("grounded"):
        badges.append("✅ Grounded")
    elif meta.get("injection_detected"):
        badges.append("🛡️ Security Guard")
    elif meta.get("refused"):
        badges.append("⚠️ Insufficient Evidence")
    badges.append(f"⏱️ {meta.get('total_latency_ms', 0):.0f} ms")
    badges.append(f"🔢 {usage.get('total_tokens', 0)} tok")
    st.caption(" · ".join(badges))


def _render_chat_tab(
    client: KnowledgeAPIClient,
    filters: dict[str, Any],
    top_k: int,
) -> None:
    st.markdown("#### Enterprise Knowledge Chat")

    # Scrollable chat transcript between the fixed top navigation and fixed bottom input
    chat_container = st.container(height=500, border=False)
    with chat_container:
        if not st.session_state.messages:
            st.info(
                "Ask a question about your indexed documents below. "
                "Answers include inline source citations, latency, and token metrics."
            )
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("meta"):
                    _render_message_badges(msg["meta"])
                    _render_citations(msg["meta"].get("citations", []))

    # Rendered outside the scroll container so Streamlit pins it to the viewport bottom
    prompt = st.chat_input("Ask a question about your indexed enterprise documents...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with chat_container:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base and synthesizing grounded answer..."):
                try:
                    result = client.query(
                        question=prompt,
                        conversation_id=st.session_state.conversation_id,
                        filters=filters,
                        top_k=top_k,
                    )
                    st.markdown(result["answer"])
                    _render_message_badges(result)
                    _render_citations(result.get("citations", []))
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result["answer"],
                            "meta": result,
                        }
                    )
                except httpx.HTTPStatusError as exc:
                    err_msg = f"API error ({exc.response.status_code}): {exc.response.text}"
                    st.error(err_msg)
                except httpx.TimeoutException:
                    st.error(
                        "Request timed out waiting for the backend/Bedrock response. "
                        "Please check Terminal 1 (uvicorn) logs and try asking again."
                    )
                except httpx.HTTPError as exc:
                    st.error(f"Connection error: {exc}")


def _render_documents_tab(client: KnowledgeAPIClient) -> None:
    st.header("Document Ingestion & Library")
    st.write("Upload **PDF**, **DOCX**, **TXT**, or **Markdown** files with SHA256 deduplication.")

    with st.form("upload_form", clear_on_submit=True):
        uploaded = st.file_uploader(
            "Choose a document",
            type=["pdf", "docx", "txt", "md"],
        )
        col1, col2, col3, col4 = st.columns(4)
        department = col1.text_input("Department", value="general")
        category = col2.text_input("Category", value="policy")
        author = col3.text_input("Author", value="unknown")
        version = col4.text_input("Version", value="1.0")
        force_reindex = st.checkbox("Force re-index if SHA256 already exists", value=False)
        submitted = st.form_submit_button("Ingest Document", use_container_width=True)

    if submitted:
        if uploaded is None:
            st.warning("Please select a file before submitting.")
        else:
            metadata = {
                "department": department.strip() or "general",
                "category": category.strip() or "policy",
                "author": author.strip() or "unknown",
                "version": version.strip() or "1.0",
            }
            try:
                with st.spinner(f"Ingesting {uploaded.name}..."):
                    res = client.ingest_document(
                        filename=uploaded.name,
                        content=uploaded.getvalue(),
                        metadata=metadata,
                        force_reindex=force_reindex,
                    )
                if res["status"] == "skipped_duplicate":
                    st.info(f"Duplicate skipped (`{res['doc_id']}`): {res['message']}")
                else:
                    st.success(
                        f"**{res['status'].upper()}**: `{res['filename']}` "
                        f"({res['chunk_count']} chunks in {res['latency_ms']:.1f} ms)"
                    )
            except httpx.HTTPStatusError as exc:
                st.error(f"Ingestion failed ({exc.response.status_code}): {exc.response.text}")
            except httpx.HTTPError as exc:
                st.error(f"Connection error: {exc}")

    st.markdown("---")
    st.subheader("Indexed Documents")
    try:
        listing = client.list_documents()
        docs = listing.get("documents", [])
        if not docs:
            st.info("No documents indexed yet. Upload a document above to get started.")
            return
        for doc in docs:
            with st.container(border=True):
                c1, c2, c3 = st.columns([5, 1.5, 1.2])
                c1.markdown(
                    f"**{doc['filename']}** (`{doc['file_type']}`)  \n"
                    f"ID: `{doc['doc_id']}` · Chunks: `{doc['chunk_count']}` · "
                    f"SHA256: `{doc['sha256'][:12]}...`  \n"
                    f"Dept: `{doc['metadata'].get('department', 'general')}` · "
                    f"Category: `{doc['metadata'].get('category', 'knowledge')}` · "
                    f"Updated: `{doc['updated_at'][:19]}Z`"
                )
                if c2.button("Re-index", key=f"reindex_{doc['doc_id']}", use_container_width=True):
                    try:
                        res = client.reindex_document(doc["doc_id"])
                        st.success(res["message"])
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Re-index failed: {exc}")
                if c3.button("Delete", key=f"delete_{doc['doc_id']}", use_container_width=True):
                    try:
                        client.delete_document(doc["doc_id"])
                        st.success(f"Deleted `{doc['doc_id']}`")
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Delete failed: {exc}")
    except httpx.HTTPError as exc:
        st.error(f"Failed to list documents: {exc}")


def _render_metrics_tab(client: KnowledgeAPIClient) -> None:
    st.header("Observability & Performance Metrics")
    if st.button("Refresh Metrics"):
        st.rerun()

    try:
        payload = client.metrics()
        m = payload.get("metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Queries", m.get("total_queries", 0))
        c2.metric("Avg Latency (ms)", f"{m.get('avg_query_latency_ms', 0):.1f}")
        c3.metric("P95 Latency (ms)", f"{m.get('p95_query_latency_ms', 0):.1f}")
        c4.metric("Total Tokens", m.get("total_tokens", 0))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Indexed Docs", payload.get("indexed_documents", 0))
        c6.metric("Indexed Chunks", payload.get("indexed_chunks", 0))
        c7.metric("Duplicate Skips", m.get("duplicate_skips", 0))
        c8.metric("Blocked Injections", m.get("blocked_injections", 0))

        st.markdown("---")
        st.subheader("Raw Telemetry Snapshot")
        st.json(payload)
    except httpx.HTTPError as exc:
        st.error(f"Failed to load metrics: {exc}")


def main(client: Any | None = None) -> None:
    _init_state()
    st.markdown(_LAYOUT_CSS, unsafe_allow_html=True)
    active_client = client if client is not None else _get_client()
    filters, top_k = _render_sidebar(active_client)

    with st.container():
        st.markdown('<div id="top-nav-anchor"></div>', unsafe_allow_html=True)
        selected_view = st.radio(
            "Navigation",
            options=["💬 Chat Assistant", "📄 Knowledge Base", "📊 Metrics & Health"],
            horizontal=True,
            label_visibility="collapsed",
        )

    if selected_view == "💬 Chat Assistant":
        _render_chat_tab(active_client, filters, top_k)
    elif selected_view == "📄 Knowledge Base":
        _render_documents_tab(active_client)
    else:
        _render_metrics_tab(active_client)


if __name__ == "__main__":
    main()
