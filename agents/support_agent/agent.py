"""Google ADK support agent definition."""

from __future__ import annotations

import os

from google.adk import Agent

from agents.support_agent.guardrails import SUPPORT_AGENT_INSTRUCTION
from agents.support_agent.tools import search_knowledge_base

root_agent = Agent(
    name="support_agent",
    model=os.getenv("GOOGLE_ADK_MODEL", "gemini-3.5-flash"),
    description="Answers enterprise support questions using the internal knowledge base.",
    instruction=SUPPORT_AGENT_INSTRUCTION,
    tools=[search_knowledge_base],
)
