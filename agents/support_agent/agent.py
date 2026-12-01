"""Google ADK support agent definition."""

from __future__ import annotations

import os

from google.adk import Agent

from .guardrails import (
    ESCALATION_AGENT_INSTRUCTION,
    KNOWLEDGE_AGENT_INSTRUCTION,
    SUPPORT_AGENT_INSTRUCTION,
    before_model_callback,
    before_tool_callback,
)
from .tools import create_support_ticket, search_knowledge_base

_MODEL_NAME = os.getenv("GOOGLE_ADK_MODEL", "gemini-3.5-flash")
if _MODEL_NAME.startswith("ollama_chat/"):
    from google.adk.models.lite_llm import LiteLlm

    _MODEL = LiteLlm(model=_MODEL_NAME)
else:
    _MODEL = _MODEL_NAME

knowledge_agent = Agent(
    name="knowledge_agent",
    model=_MODEL,
    description=(
        "Answers questions about enterprise support procedures, product facts, "
        "and policies using the knowledge base."
    ),
    instruction=KNOWLEDGE_AGENT_INSTRUCTION,
    tools=[search_knowledge_base],
    before_model_callback=before_model_callback,
    before_tool_callback=before_tool_callback,
)

escalation_agent = Agent(
    name="escalation_agent",
    model=_MODEL,
    description=(
        "Logs a local support escalation when a user explicitly requests human "
        "support or confirms escalation."
    ),
    instruction=ESCALATION_AGENT_INSTRUCTION,
    tools=[create_support_ticket],
    before_model_callback=before_model_callback,
    before_tool_callback=before_tool_callback,
)

root_agent = Agent(
    name="support_agent",
    model=_MODEL,
    description="Routes enterprise IT support questions to the appropriate specialist.",
    instruction=SUPPORT_AGENT_INSTRUCTION,
    sub_agents=[knowledge_agent, escalation_agent],
    before_model_callback=before_model_callback,
    before_tool_callback=before_tool_callback,
)
