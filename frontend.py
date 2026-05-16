"""
frontend.py
-----------
Streamlit frontend for the Healthcare AI Assistant.
Calls the FastAPI backend running on localhost:8000.

Run with:
    streamlit run frontend.py
"""

import streamlit as st
import requests

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Healthcare AI Assistant",
    page_icon=None,
    layout="centered"
)

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

API_BASE = "http://localhost:8000"

INTENT_LABELS = {
    "knowledge": "Document Knowledge",
    "appointment": "Appointment Booking",
    "emergency": "Emergency Detected",
}

CONFIDENCE_LABELS = {
    "high": "High",
    "medium": "Medium",
    "not_found": "Not Found",
}

SAMPLE_QUESTIONS = [
    "Can a patient request a medication refill through telehealth?",
    "Can I book a cardiology appointment for Monday?",
    "What are my rights regarding my health information?",
    "What should I do after being discharged from hospital?",
    "How does cashless hospitalization work?",
    "What medications cannot be refilled via telehealth?",
    "I am having chest pain and cannot breathe",
    "How do I fix a flat tire?",
]

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------

st.markdown("""
<div style='text-align: center; padding: 1rem 0'>
    <h1>Healthcare AI Assistant</h1>
    <p style='color: grey;'>Ask questions about hospital policies, appointments, medications, and more.</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("System Controls")

    # Health check
    st.subheader("API Status")
    if st.button("Check API Health", use_container_width=True):
        try:
            response = requests.get(f"{API_BASE}/health", timeout=5)
            data = response.json()
            st.success("API is running")
            st.json(data)
        except Exception as e:
            st.error(f"API unreachable\n{e}")

    st.divider()

    # Ingest documents
    st.subheader("Document Ingestion")
    st.caption("Run this once before asking questions.")
    if st.button("Ingest Documents", use_container_width=True, type="primary"):
        with st.spinner("Ingesting documents into ChromaDB..."):
            try:
                response = requests.post(f"{API_BASE}/ingest", timeout=120)
                data = response.json()
                if response.status_code == 200:
                    st.success(data["message"])
                    st.metric("Documents Loaded", data["documents_loaded"])
                    st.metric("Chunks Created", data["chunks_created"])
                else:
                    st.error(f"Ingestion failed: {data.get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    # Sample questions
    st.subheader("Sample Questions")
    st.caption("Click any question to load it into the chat.")
    for q in SAMPLE_QUESTIONS:
        label = q[:50] + "..." if len(q) > 50 else q
        if st.button(label, use_container_width=True, key=f"sample_{q[:20]}"):
            st.session_state["prefill_question"] = q

# ---------------------------------------------------------------------------
# CHAT HISTORY
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Render sources if present
        if message.get("sources"):
            with st.expander(f"Sources ({len(message['sources'])})"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**{i}. {source['document']}**")
                    st.caption(source["chunk"])
                    if i < len(message["sources"]):
                        st.divider()

        # Render metadata if present
        if message.get("metadata"):
            meta = message["metadata"]
            intent = meta.get("intent", "knowledge")
            confidence = meta.get("confidence", "")
            intent_label = INTENT_LABELS.get(intent, intent)
            confidence_label = CONFIDENCE_LABELS.get(confidence, confidence)

            cols = st.columns(2)
            cols[0].caption(f"Intent: {intent_label}")
            cols[1].caption(f"Confidence: {confidence_label}")

# ---------------------------------------------------------------------------
# QUESTION INPUT
# ---------------------------------------------------------------------------

# Handle prefilled question from sidebar sample buttons
prefill = st.session_state.pop("prefill_question", "")

question = st.chat_input(placeholder="Ask a healthcare question...")

# Use prefill if no direct input
if prefill and not question:
    question = prefill

# ---------------------------------------------------------------------------
# HANDLE QUESTION
# ---------------------------------------------------------------------------

if question:
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Add to history
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Call API and display response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                response = requests.post(
                    f"{API_BASE}/ask",
                    json={"question": question},
                    timeout=120
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    confidence = data.get("confidence", "")
                    intent = data.get("intent", "knowledge")

                    # Display answer
                    st.markdown(answer)

                    # Display sources if any
                    if sources:
                        with st.expander(f"Sources ({len(sources)})"):
                            for i, source in enumerate(sources, 1):
                                st.markdown(f"**{i}. {source['document']}**")
                                st.caption(source["chunk"])
                                if i < len(sources):
                                    st.divider()

                    # Display metadata
                    intent_label = INTENT_LABELS.get(intent, intent)
                    confidence_label = CONFIDENCE_LABELS.get(confidence, confidence)
                    cols = st.columns(2)
                    cols[0].caption(f"Intent: {intent_label}")
                    cols[1].caption(f"Confidence: {confidence_label}")

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "metadata": {
                            "confidence": confidence,
                            "intent": intent
                        }
                    })

                elif response.status_code == 400:
                    error_msg = response.json().get("detail", "Bad request")
                    st.error(error_msg)
                    if "ingest" in error_msg.lower():
                        st.info("Click Ingest Documents in the sidebar first.")

                else:
                    st.error(f"Server error ({response.status_code}). Is the API running?")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the API. Make sure uvicorn app.main:app --reload is running.")
            except requests.exceptions.Timeout:
                st.error("Request timed out. The LLM may still be loading — try again in a moment.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

# ---------------------------------------------------------------------------
# CLEAR CHAT
# ---------------------------------------------------------------------------

if st.session_state.messages:
    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()