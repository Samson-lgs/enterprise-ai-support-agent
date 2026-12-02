"""Animated Streamlit support console."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def _is_local_url(url: str) -> bool:
    return urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1"}


def _configured_url(name: str, default: str) -> str:
    value = os.getenv(name)
    if not value:
        try:
            value = st.secrets.get(name, default)
        except StreamlitSecretNotFoundError:
            value = default
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value.rstrip("/")


AGENT_SERVICE_URL = _configured_url(
    "AGENT_SERVICE_URL",
    "http://127.0.0.1:8002",
)
AGENT_SERVICE_IS_LOCAL = _is_local_url(AGENT_SERVICE_URL)

QUICK_PROMPTS = (
    ("Identity & access", "Which identity providers does NovaCloud support?"),
    ("Workspace policy", "How is enterprise data residency configured?"),
    ("Talk to a person", "I need help from a human support specialist."),
)

st.set_page_config(
    page_title="Orbit | Enterprise Support",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --orbit-bg: #080d13;
        --orbit-panel: rgba(15, 23, 33, 0.88);
        --orbit-line: rgba(168, 193, 214, 0.12);
        --orbit-muted: #93a2b3;
        --orbit-text: #e8f0f7;
        --orbit-cyan: #7de8e0;
        --orbit-lime: #c3f28c;
        --orbit-violet: #a99bff;
    }

    .stApp {
        color: var(--orbit-text);
        background:
            radial-gradient(ellipse at 75% 3%, rgba(35, 111, 121, 0.18), transparent 34rem),
            radial-gradient(ellipse at 8% 30%, rgba(71, 66, 133, 0.14), transparent 28rem),
            var(--orbit-bg);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 19, 0.65);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d141d 0%, #0a1017 100%);
        border-right: 1px solid var(--orbit-line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    .block-container {
        max-width: 1160px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }

    .orbit-brand {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin: 0.25rem 0 2rem;
    }

    .orbit-brand-mark {
        display: grid;
        width: 2.8rem;
        height: 2.8rem;
        place-items: center;
        border: 1px solid rgba(125, 232, 224, 0.42);
        border-radius: 0.95rem;
        color: var(--orbit-cyan);
        background: linear-gradient(145deg, rgba(125, 232, 224, 0.18), rgba(169, 155, 255, 0.1));
        box-shadow: 0 0 28px rgba(125, 232, 224, 0.12);
        font-size: 1.35rem;
    }

    .orbit-brand-name {
        color: var(--orbit-text);
        font-size: 1rem;
        font-weight: 750;
        letter-spacing: 0.13em;
    }

    .orbit-brand-caption,
    .sidebar-label,
    .eyebrow,
    .quick-label {
        color: var(--orbit-muted);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }

    .sidebar-label {
        margin: 1.65rem 0 0.6rem;
    }

    .stButton > button {
        min-height: 2.8rem;
        border: 1px solid var(--orbit-line);
        border-radius: 0.8rem;
        color: var(--orbit-text);
        background: rgba(255, 255, 255, 0.035);
        transition: border-color 180ms ease, background 180ms ease, transform 180ms ease;
    }

    .stButton > button:hover {
        border-color: rgba(125, 232, 224, 0.48);
        color: #fff;
        background: rgba(125, 232, 224, 0.08);
        transform: translateY(-1px);
    }

    .hero-shell {
        position: relative;
        display: grid;
        grid-template-columns: minmax(0, 1fr) 230px;
        align-items: center;
        gap: 2rem;
        overflow: hidden;
        margin: 0.5rem 0 1.7rem;
        padding: clamp(1.5rem, 4vw, 3rem);
        border: 1px solid rgba(168, 193, 214, 0.15);
        border-radius: 1.6rem;
        background:
            linear-gradient(112deg, rgba(19, 31, 43, 0.96), rgba(15, 21, 33, 0.82)),
            var(--orbit-panel);
        box-shadow: 0 24px 80px rgba(0, 0, 0, 0.24);
    }

    .hero-shell::before {
        position: absolute;
        top: -9rem;
        right: 7rem;
        width: 22rem;
        height: 22rem;
        border-radius: 50%;
        background: rgba(85, 210, 204, 0.08);
        content: "";
        filter: blur(42px);
        pointer-events: none;
    }

    .hero-copy,
    .orbit-visual {
        position: relative;
        z-index: 1;
    }

    .hero-kicker {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 1.1rem;
        color: var(--orbit-cyan);
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.17em;
        text-transform: uppercase;
    }

    .signal-dot {
        width: 0.48rem;
        height: 0.48rem;
        border-radius: 50%;
        background: var(--orbit-lime);
        box-shadow: 0 0 0 0 rgba(195, 242, 140, 0.55);
        animation: signal-pulse 2.4s ease-out infinite;
    }

    .hero-title {
        max-width: 700px;
        margin: 0;
        color: #f3f8fc;
        font-size: clamp(2.2rem, 5vw, 4.3rem);
        font-weight: 720;
        letter-spacing: -0.065em;
        line-height: 1.02;
    }

    .hero-title span {
        color: var(--orbit-cyan);
    }

    .hero-description {
        max-width: 610px;
        margin: 1rem 0 0;
        color: #a9b8c7;
        font-size: 1rem;
        line-height: 1.7;
    }

    .orbit-visual {
        display: grid;
        width: 205px;
        height: 205px;
        place-items: center;
        justify-self: center;
    }

    .orbit-ring {
        position: absolute;
        width: 182px;
        height: 182px;
        border: 1px solid rgba(125, 232, 224, 0.25);
        border-radius: 50%;
        animation: orbit-spin 22s linear infinite;
    }

    .orbit-ring::before,
    .orbit-ring::after {
        position: absolute;
        width: 0.55rem;
        height: 0.55rem;
        border-radius: 50%;
        content: "";
    }

    .orbit-ring::before {
        top: 1.4rem;
        left: 1.4rem;
        background: var(--orbit-lime);
        box-shadow: 0 0 18px rgba(195, 242, 140, 0.75);
    }

    .orbit-ring::after {
        right: 0.6rem;
        bottom: 3.2rem;
        width: 0.38rem;
        height: 0.38rem;
        background: var(--orbit-violet);
        box-shadow: 0 0 16px rgba(169, 155, 255, 0.7);
    }

    .orbit-ring-inner {
        position: absolute;
        width: 124px;
        height: 124px;
        border: 1px dashed rgba(169, 155, 255, 0.34);
        border-radius: 50%;
        animation: orbit-spin 16s linear infinite reverse;
    }

    .orbit-core {
        display: grid;
        width: 72px;
        height: 72px;
        place-items: center;
        border: 1px solid rgba(125, 232, 224, 0.38);
        border-radius: 24px;
        color: #eafffa;
        background: linear-gradient(145deg, rgba(76, 187, 184, 0.38), rgba(76, 75, 139, 0.42));
        box-shadow: 0 0 44px rgba(72, 196, 190, 0.2), inset 0 0 24px rgba(255, 255, 255, 0.08);
        font-size: 1.9rem;
        animation: core-float 4s ease-in-out infinite;
    }

    .quick-label {
        margin: 1.4rem 0 0.8rem;
    }

    .quick-card-title {
        margin-bottom: 0.25rem;
        color: #dce8f1;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .quick-card-copy {
        min-height: 2.6rem;
        margin: 0 0 0.7rem;
        color: var(--orbit-muted);
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .section-heading {
        margin: 2rem 0 0.35rem;
        color: #f1f6fa;
        font-size: 1.35rem;
        font-weight: 670;
        letter-spacing: -0.035em;
    }

    .section-subtitle {
        margin: 0 0 1.1rem;
        color: var(--orbit-muted);
        font-size: 0.9rem;
    }

    [data-testid="stChatMessage"] {
        margin: 0.75rem 0;
        padding: 1.1rem 1.2rem;
        border: 1px solid var(--orbit-line);
        border-radius: 1.1rem;
        background: rgba(15, 23, 33, 0.72);
        animation: message-in 320ms ease-out both;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        border-color: rgba(125, 232, 224, 0.16);
        background: rgba(24, 39, 49, 0.8);
    }

    [data-testid="stChatInput"] {
        border: 1px solid rgba(125, 232, 224, 0.25);
        border-radius: 1.1rem;
        background: rgba(13, 21, 29, 0.96);
        box-shadow: 0 14px 40px rgba(0, 0, 0, 0.23);
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(125, 232, 224, 0.65);
        box-shadow: 0 0 0 3px rgba(125, 232, 224, 0.08);
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--orbit-line);
        border-radius: 0.8rem;
        background: rgba(255, 255, 255, 0.025);
    }

    [data-testid="stAlert"] {
        border-radius: 0.8rem;
    }

    .sidebar-footnote {
        margin-top: 2rem;
        padding: 0.9rem;
        border: 1px solid var(--orbit-line);
        border-radius: 0.85rem;
        color: var(--orbit-muted);
        background: rgba(255, 255, 255, 0.025);
        font-size: 0.75rem;
        line-height: 1.55;
    }

    @keyframes signal-pulse {
        0% { box-shadow: 0 0 0 0 rgba(195, 242, 140, 0.42); }
        75%, 100% { box-shadow: 0 0 0 9px rgba(195, 242, 140, 0); }
    }

    @keyframes orbit-spin {
        to { transform: rotate(360deg); }
    }

    @keyframes core-float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-7px); }
    }

    @keyframes message-in {
        from { opacity: 0; transform: translateY(7px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (max-width: 760px) {
        .hero-shell {
            grid-template-columns: 1fr;
            gap: 0.7rem;
        }

        .orbit-visual {
            width: 150px;
            height: 150px;
            justify-self: start;
            margin-top: 0.5rem;
            transform: scale(0.78);
            transform-origin: left center;
        }

        .quick-card-copy {
            min-height: 0;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
            scroll-behavior: auto !important;
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None

with st.sidebar:
    st.markdown(
        """
        <div class="orbit-brand">
            <div class="orbit-brand-mark">✳</div>
            <div>
                <div class="orbit-brand-name">ORBIT</div>
                <div class="orbit-brand-caption">Support intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-label">Workspace</div>', unsafe_allow_html=True)
    if st.button("＋  Start a new conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()

    st.markdown('<div class="sidebar-label">Service connection</div>', unsafe_allow_html=True)
    if st.button("Check service status", use_container_width=True):
        services = (
            (
                "RAG service",
                _configured_url("RAG_SERVICE_URL", "http://127.0.0.1:8001"),
            ),
            ("Agent service", AGENT_SERVICE_URL),
        )
        for name, base_url in services:
            try:
                response = requests.get(f"{base_url}/health", timeout=3)
                response.raise_for_status()
                status = response.json()
            except requests.RequestException as exc:
                st.error(f"{name} is unavailable: {exc}")
            else:
                if status.get("status") == "ok":
                    st.success(f"{name} is online.")
                else:
                    st.warning(f"{name} returned an unexpected health response.")

    st.markdown(
        """
        <div class="sidebar-footnote">
            Answers are grounded in the connected knowledge base. If a source
            does not contain enough information, ask for a human specialist.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <section class="hero-shell">
        <div class="hero-copy">
            <div class="hero-kicker"><span class="signal-dot"></span> ORBIT · SUPPORT DESK</div>
            <h1 class="hero-title">Support that gets<br>to the <span>signal.</span></h1>
            <p class="hero-description">
                Ask about a policy, product, or troubleshooting step. Get a clear
                answer with source citations, or route the issue to a human.
            </p>
        </div>
        <div class="orbit-visual" aria-hidden="true">
            <div class="orbit-ring"></div>
            <div class="orbit-ring-inner"></div>
            <div class="orbit-core">✳</div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

if AGENT_SERVICE_IS_LOCAL:
    st.info(
        "Chat is configured for a local Agent API. On Streamlit Community Cloud, "
        "localhost points to the hosted app—not your computer. Deploy the Agent "
        "and RAG APIs, then set `AGENT_SERVICE_URL` and `RAG_SERVICE_URL` in "
        "Manage app → Settings → Secrets."
    )

if not st.session_state.messages:
    st.markdown('<div class="quick-label">Pick a starting point</div>', unsafe_allow_html=True)
    prompt_columns = st.columns(3)
    for column, (title, prompt_text) in zip(prompt_columns, QUICK_PROMPTS):
        with column:
            st.markdown(f'<div class="quick-card-title">{title}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="quick-card-copy">{prompt_text}</p>',
                unsafe_allow_html=True,
            )
            if st.button("Explore →", key=f"quick_{title}", use_container_width=True):
                st.session_state.queued_prompt = prompt_text

    st.markdown(
        '<div class="section-heading">Your support workspace</div>'
        '<div class="section-subtitle">A grounded answer starts with a good question.</div>',
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            continue

        st.markdown(message["content"])
        if message["role"] != "assistant":
            continue

        citations = message.get("citations", [])
        if citations:
            with st.expander("Sources used"):
                for citation in citations:
                    st.write(
                        f"{citation['source_filename']} — {citation['section']} "
                        f"({citation['chunk_id']})"
                    )

        ticket_ids = message.get("ticket_ids", [])
        if ticket_ids:
            st.success(f"Escalation ticket: {', '.join(ticket_ids)}")

        turn_id = message.get("turn_id")
        session_id = message.get("session_id")
        if turn_id and session_id:
            if message.get("feedback_submitted"):
                st.caption("Thanks — your feedback was recorded.")
            else:
                rating = st.feedback("thumbs", key=f"feedback_{turn_id}")
                if rating is not None:
                    rating_value = "up" if rating == 1 else "down"
                    try:
                        feedback_response = requests.post(
                            f"{AGENT_SERVICE_URL}/feedback",
                            json={
                                "session_id": session_id,
                                "turn_id": turn_id,
                                "rating": rating_value,
                            },
                            timeout=5,
                        )
                        feedback_response.raise_for_status()
                    except requests.RequestException as exc:
                        st.error(f"Could not record feedback: {exc}")
                    else:
                        message["feedback_submitted"] = True
                        st.caption("Thanks — your feedback was recorded.")

prompt = st.chat_input(
    "Ask about access, policies, devices, or troubleshooting…",
    key="support_chat_input",
)
queued_prompt = st.session_state.pop("queued_prompt", None)
prompt = prompt or queued_prompt
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    payload = {"message": prompt}
    if st.session_state.session_id:
        payload["session_id"] = st.session_state.session_id

    try:
        response = requests.post(
            f"{AGENT_SERVICE_URL}/chat",
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        chat_result = response.json()
    except requests.RequestException:
        if AGENT_SERVICE_IS_LOCAL:
            error_message = (
                "The Agent API is not reachable at its local-only address. "
                "On Streamlit Community Cloud, deploy the Agent and RAG APIs "
                "and set `AGENT_SERVICE_URL` and `RAG_SERVICE_URL` in "
                "Manage app → Settings → Secrets. For local development, "
                "start the Agent API at the configured address."
            )
        else:
            error_message = (
                "The Agent API is temporarily unavailable. Use “Check service "
                "status” in the sidebar, then try again."
            )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": error_message,
                "error": True,
            }
        )
    else:
        st.session_state.session_id = chat_result["session_id"]
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": chat_result["answer"],
                "session_id": chat_result["session_id"],
                "turn_id": chat_result["turn_id"],
                "citations": chat_result["citations"],
                "ticket_ids": chat_result["ticket_ids"],
            }
        )
    st.rerun()
