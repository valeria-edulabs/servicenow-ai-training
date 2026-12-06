"""
Streamlit UI for the 2-Step RAG backend (backend_2step.py).

Run:
    streamlit run rag_vectors/frontend_2step.py

Each turn shows:
  1. 🔎 Retrieved context  (step 1 - always runs, no LLM)
  2. 💬 The answer          (step 2 - single LLM call with the context injected)
"""
import os
import sys
import uuid

import streamlit as st

# backend_2step uses a plain `from data_preprocessing import ...`,
# so put this folder on the path (works no matter where streamlit is launched from)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend_2step import stream  # noqa: E402

CHUNK_SEPARATOR = "\n\n---\n\n"  # must match the join in backend_2step.retrieve()


def extract_text(content) -> str:
    """Gemini may return content as a str or as a list of parts."""
    if isinstance(content, str):
        return content
    text = ""
    for part in content or []:
        if isinstance(part, dict) and part.get("type") == "text":
            text += part.get("text", "")
        elif isinstance(part, str):
            text += part
    return text


def render_context(context: str, expanded: bool = False):
    chunks = [c for c in context.split(CHUNK_SEPARATOR) if c.strip()]
    with st.expander(f"🔎 Step 1 · Retrieved {len(chunks)} chunks", expanded=expanded):
        for i, chunk in enumerate(chunks, 1):
            st.markdown(f"**Chunk {i}**")
            st.text(chunk)
            if i < len(chunks):
                st.divider()


# ---------------- Page setup ----------------
st.set_page_config(page_title="Mortgage 2-Step RAG", page_icon="🏠", layout="centered")
st.title("🏠 Mortgage Assistant · 2-Step RAG")
st.caption("question ──► **1. retrieve** (vector DB) ──► **2. generate** (LLM + context) ──► answer")

if "history_by_thread" not in st.session_state:
    st.session_state.history_by_thread = {}
if "default_thread" not in st.session_state:
    st.session_state.default_thread = f"session_{uuid.uuid4().hex[:6]}"

with st.sidebar:
    st.header("⚙️ Configuration")
    thread_id = st.text_input("Thread ID", value=st.session_state.default_thread)
    show_context_open = st.toggle("Expand retrieved context", value=False)
    st.markdown("---")
    if st.button("🆕 New conversation"):
        # The backend's MemorySaver keys history by thread_id, so a new id = fresh memory
        st.session_state.default_thread = f"session_{uuid.uuid4().hex[:6]}"
        st.rerun()
    st.markdown("---")
    st.markdown(
        "**2-Step vs Agentic RAG**\n\n"
        "- Retrieval **always** runs, exactly once\n"
        "- One LLM call per question\n"
        "- The LLM can't rephrase or search again"
    )

messages = st.session_state.history_by_thread.setdefault(thread_id, [])

# ---------------- Render history ----------------
for msg in messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            if msg.get("context"):
                render_context(msg["context"], expanded=show_context_open)
            st.markdown(msg["content"])

# ---------------- New question ----------------
if prompt := st.chat_input("Ask about mortgage tracks, eligibility, LTV..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        context, answer = "", ""
        with st.spinner("Step 1 · retrieving from vector DB..."):
            gen = stream(prompt, thread_id)
            first = next(gen, None)  # retrieve always comes first
        if first and "tools" in first:
            context = first["tools"]["messages"][0].content
            render_context(context, expanded=show_context_open)

        with st.spinner("Step 2 · generating answer..."):
            for chunk in gen:
                if "model" in chunk:
                    answer += extract_text(chunk["model"]["messages"][-1].content)
        st.markdown(answer or "_No answer returned._")

    messages.append({"role": "assistant", "content": answer, "context": context})
