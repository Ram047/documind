"""
DocuMind Streamlit Frontend
- Upload documents via sidebar
- Ask questions and see RAG answers with source citations
"""

import streamlit as st
import requests
import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DocuMind — Document Q&A",
    page_icon="🧠",
    layout="wide",
)

# ── Sidebar: Upload ────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 Upload Documents")
    st.caption("Supported: PDF, TXT (max 10 MB each)")

    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt"])

    if uploaded_file and st.button("⬆️ Ingest Document", use_container_width=True):
        with st.spinner("Chunking, embedding, and indexing..."):
            resp = requests.post(
                f"{BACKEND_URL}/ingest",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                timeout=120,
            )
        if resp.status_code == 200:
            data = resp.json()
            st.success(
                f"✅ Indexed **{data['chunks_indexed']} chunks**\n\n"
                f"Doc ID: `{data['doc_id']}`"
            )
        else:
            st.error(f"Ingestion failed: {resp.text}")

    st.divider()
    top_k = st.slider("📌 Chunks to retrieve (top_k)", 1, 10, 5)

    st.divider()
    st.caption("🔍 Powered by [Endee](https://endee.io) vector DB")

# ── Main: Q&A ─────────────────────────────────────────────────────────────────
st.title("🧠 DocuMind")
st.subheader("Ask questions about your uploaded documents")

# Chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("📚 Source Chunks"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source_file']}** — chunk #{src['chunk_index']} "
                        f"(similarity: `{src['similarity']}`)"
                    )
                    st.text(src["text"][:400] + "..." if len(src["text"]) > 400 else src["text"])
                    st.divider()

# Input box
question = st.chat_input("Ask a question about your documents...")

if question:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Call backend RAG pipeline
    with st.chat_message("assistant"):
        with st.spinner("Searching Endee index and generating answer..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/query",
                    json={"question": question, "top_k": top_k},
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data["sources"]

                    st.markdown(answer)
                    with st.expander("📚 Source Chunks"):
                        for src in sources:
                            st.markdown(
                                f"**{src['source_file']}** — chunk #{src['chunk_index']} "
                                f"(similarity: `{src['similarity']}`)"
                            )
                            st.text(
                                src["text"][:400] + "..."
                                if len(src["text"]) > 400
                                else src["text"]
                            )
                            st.divider()

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                else:
                    err = f"❌ Backend error: {resp.text}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})

            except requests.exceptions.ConnectionError:
                err = "❌ Cannot reach backend. Is the FastAPI server running?"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})