"""Streamlit chat UI for the clinical-research-assistant.

Sends questions to the FastAPI backend (POST /ask) and renders the answer,
citations, agent trace, and per-request stats in a clean chat interface.

Usage::

    # 1. Start the API in one terminal
    uvicorn cra.api.app:app --reload

    # 2. Start the UI in another terminal
    streamlit run ui/app.py

The API base URL defaults to http://localhost:8000 and can be overridden with
the CRA_API_URL environment variable.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("CRA_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Clinical Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- CSS ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .citation-badge {
        display: inline-block;
        background: #1f4068;
        color: #e0f0ff;
        border-radius: 4px;
        padding: 2px 8px;
        margin: 2px 3px;
        font-size: 0.78em;
        font-family: monospace;
    }
    .disclaimer {
        background: #2a2a2a;
        border-left: 3px solid #f0a500;
        padding: 8px 12px;
        border-radius: 4px;
        font-size: 0.82em;
        color: #ccc;
        margin-top: 8px;
    }
    .refused-banner {
        background: #3d1f1f;
        border-left: 3px solid #e05555;
        padding: 8px 12px;
        border-radius: 4px;
        color: #ffb3b3;
        margin-bottom: 8px;
    }
    .metric-row {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-top: 6px;
    }
    .metric-pill {
        background: #1a1a2e;
        border: 1px solid #333;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.78em;
        color: #aaa;
    }
    .trace-step {
        border-left: 2px solid #333;
        padding: 4px 10px;
        margin: 4px 0;
        font-size: 0.82em;
        color: #aaa;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- Helper ---------------------------------------------------------------


def render_response(data: dict) -> None:
    """Render one /ask response object into the current chat message."""

    # Refused banner
    if data.get("insufficient_evidence"):
        st.markdown(
            '<div class="refused-banner">'
            "⚠️ <strong>Insufficient evidence</strong> — the documents do not "
            "contain enough information to answer this question confidently."
            "</div>",
            unsafe_allow_html=True,
        )

    # Answer — strip the boilerplate disclaimer line (shown separately below)
    answer_text = "\n".join(
        line for line in data["answer"].splitlines() if "not medical advice" not in line.lower()
    ).strip()
    st.markdown(answer_text)

    # Citation badges
    citations: list[str] = data.get("citations", [])
    if citations:
        badges = "".join(f'<span class="citation-badge">{c}</span>' for c in citations)
        st.markdown(f"**Sources:** {badges}", unsafe_allow_html=True)

    # Disclaimer (always present)
    st.markdown(
        '<div class="disclaimer">'
        "ℹ️ Automated summary of research documents for informational purposes "
        "only. <strong>Not medical advice.</strong>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Stats pills
    lat_s = data.get("latency_ms", 0) / 1000
    cost = data.get("estimated_cost_usd", 0)
    conf = data.get("retrieval_confidence", 0)
    tok = data.get("tokens", {})
    st.markdown(
        f'<div class="metric-row">'
        f'<span class="metric-pill">⏱ {lat_s:.1f}s</span>'
        f'<span class="metric-pill">💰 ${cost:.5f}</span>'
        f'<span class="metric-pill">🎯 conf {conf:.2f}</span>'
        f'<span class="metric-pill">🔤 {tok.get("total_tokens", 0)} tokens</span>'
        f'<span class="metric-pill">'
        f"🔁 {tok.get('llm_calls', 0)} calls "
        f"({tok.get('cache_hits', 0)} cached)"
        f"</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Agent trace (collapsed)
    trace: list[dict] = data.get("trace", [])
    if trace:
        icons = {"research": "🔎", "summarize": "📝", "respond": "💬"}
        with st.expander("🔍 Agent trace", expanded=False):
            for step in trace:
                icon = icons.get(step["agent"], "⚙️")
                st.markdown(
                    f'<div class="trace-step">'
                    f"{icon} <strong>{step['agent']}</strong> · "
                    f"{step['detail']} · "
                    f"{step['llm_calls']} LLM call(s) · "
                    f"{step['duration_ms']:.0f} ms"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ---- Session state init ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_questions" not in st.session_state:
    st.session_state.total_questions = 0
    st.session_state.total_cost = 0.0
    st.session_state.total_latency_ms = 0.0


# ---- Sidebar --------------------------------------------------------------
with st.sidebar:
    st.title("🔬 Clinical Research\nAssistant")
    st.caption("Agentic RAG · LangGraph · Cited evidence")
    st.divider()

    # API health
    st.markdown("**API status**")
    try:
        r = httpx.get(f"{API_URL}/health", timeout=5)
        h = r.json()
        if h.get("status") == "ok":
            st.success(f"Online · {h['num_chunks']} chunks")
        else:
            st.warning(f"Degraded: {h.get('status')}")
        st.caption(f"Provider: `{h.get('llm_provider', '?')}`")
    except Exception:
        st.error("API offline")
        st.code("uvicorn cra.api.app:app --reload", language="bash")

    st.divider()

    # Session stats
    st.markdown("**Session**")
    c1, c2 = st.columns(2)
    c1.metric("Questions", st.session_state.total_questions)
    c2.metric("Cost", f"${st.session_state.total_cost:.4f}")
    if st.session_state.total_questions > 0:
        avg_s = st.session_state.total_latency_ms / st.session_state.total_questions / 1000
        st.caption(f"Avg latency: {avg_s:.1f}s")

    st.divider()

    # Example questions as clickable buttons
    st.markdown("**Try these**")
    examples = [
        "Compare the eligibility criteria of the Velpramine and Glucoran trials",
        "What is the primary endpoint of the Neurozen Alzheimer's study?",
        "Which trials excluded patients with eGFR below 30?",
        "What were the results of the Immunova melanoma trial?",
        "Compare the dosing schedules of Cardizil and Osteobind",
        "What is the capital of Mars?",  # intentionally unanswerable
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{hash(ex)}"):
            st.session_state["prefill"] = ex
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_questions = 0
        st.session_state.total_cost = 0.0
        st.session_state.total_latency_ms = 0.0
        st.rerun()

    st.caption("Portfolio project · Synthetic data only · Not for clinical use")


# ---- Main chat area -------------------------------------------------------
st.title("🔬 Clinical Research Assistant")
st.caption(
    "Ask multi-step questions about clinical-trial documents. "
    "Answers are grounded in retrieved evidence with `[doc:section]` citations. "
    "Unanswerable questions are refused rather than guessed."
)

# Replay existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_response(msg["data"])

# Pick up a question — either from the chat input or a sidebar button
prefill = st.session_state.pop("prefill", "")
user_input = st.chat_input(
    "Ask about eligibility criteria, endpoints, results, comparisons...",
)
question = user_input or prefill

if question:
    # Show user bubble
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Call API and render response
    with st.chat_message("assistant"), st.spinner("research → summarize → respond ..."):
        try:
            resp = httpx.post(
                f"{API_URL}/ask",
                json={"question": question},
                timeout=180.0,
            )
            resp.raise_for_status()
            data = resp.json()
            render_response(data)

            # Accumulate stats
            st.session_state.total_questions += 1
            st.session_state.total_cost += data.get("estimated_cost_usd", 0.0)
            st.session_state.total_latency_ms += data.get("latency_ms", 0.0)
            st.session_state.messages.append({"role": "assistant", "data": data})

        except httpx.HTTPStatusError as exc:
            st.error(f"API returned {exc.response.status_code}: {exc.response.text[:300]}")
        except httpx.ConnectError:
            st.error(
                "Cannot reach the API at `" + API_URL + "`. "
                "Start it first:\n\n"
                "```bash\nuvicorn cra.api.app:app --reload\n```"
            )
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
