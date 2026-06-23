"""
Streamlit UI for ARAI AIS Multi-Agent RAG Chatbot.

Run:
  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(
    page_title="ARAI AIS Standards Assistant",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading AI agents...")
def load_orchestrator():
    from agents.orchestrator_agent import OrchestratorAgent
    return OrchestratorAgent()


# ── Session state ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # st.title("⚙️ Settings")
    # st.write(f"**Session:** `{st.session_state.session_id}`")

    # if st.button("🗑️ Clear Conversation"):
    #     st.session_state.messages = []
    #     st.rerun()

    st.divider()
    st.markdown("### Sample Questions")
    sample_qs = [
        "What are the rear view mirror specifications for M category vehicles per AIS-001?",
        "What EMC limits are specified for Class A vehicles in AIS-004?",
        "How should safety belt assemblies be tested as per AIS-005?",
        "What are the installation requirements for lighting in AIS-030?",
        "What is the procedure for numbering and publication of AIS standards?",
    ]
    for q in sample_qs:
        if st.button(q[:55] + "...", use_container_width=True):
            st.session_state.pending_query = q

# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🚗 ARAI AIS Standards Assistant")
st.caption("Multi-Agent RAG over Automotive Industry Standards (AIS) documents")

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("metadata"):
            meta = msg["metadata"]
            with st.expander("📊 Answer Details", expanded=False):
                col1, col2, col3 = st.columns(3)
                col1.metric("Faithfulness", f"{meta.get('faithfulness', 0):.2f}")
                col2.metric("Relevance", f"{meta.get('answer_relevance', 0):.2f}")
                col3.metric("Latency", f"{meta.get('latency_ms', 0):.0f}ms")
                if meta.get("sources"):
                    st.markdown("**Sources:**")
                    for src in meta["sources"]:
                        st.markdown(f"- `{src}`")
                if meta.get("from_cache"):
                    st.success("⚡ Answered from cache")
                if meta.get("is_complex") and meta.get("sub_queries"):
                    st.markdown("**Sub-queries used:**")
                    for i, sq in enumerate(meta.get("sub_queries", []), 1):
                        st.markdown(f"{i}. {sq}")

# Handle sample question button clicks
query = st.session_state.pop("pending_query", None)
if not query:
    query = st.chat_input("Ask a question about AIS standards...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                orchestrator = load_orchestrator()
                result = orchestrator.chat(
                    query=query,
                    session_id=st.session_state.session_id,
                )
                answer = result.get("answer", "No answer generated.")
                st.markdown(answer)

                with st.expander("📊 Answer Details", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Faithfulness", f"{result.get('faithfulness', 0):.2f}")
                    col2.metric("Relevance", f"{result.get('answer_relevance', 0):.2f}")
                    col3.metric("Latency", f"{result.get('latency_ms', 0):.0f}ms")
                    if result.get("sources"):
                        st.markdown("**Sources:**")
                        for src in result["sources"]:
                            st.markdown(f"- `{src}`")
                    if result.get("from_cache"):
                        st.success("⚡ Answered from cache")
                    if result.get("is_complex"):
                        st.markdown("**Sub-queries used:**")
                        for i, sq in enumerate(result.get("sub_queries", []), 1):
                            st.markdown(f"{i}. {sq}")

            except Exception as e:
                answer = f"⚠️ Error: {str(e)}"
                st.error(answer)
                result = {}

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "metadata": result,
    })