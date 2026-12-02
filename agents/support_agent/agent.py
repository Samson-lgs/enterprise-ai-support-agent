"""Google ADK support agent definition."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from typing import Any

from google.adk import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse

from .guardrails import (
    ESCALATION_AGENT_INSTRUCTION,
    KNOWLEDGE_AGENT_INSTRUCTION,
    SUPPORT_AGENT_INSTRUCTION,
    before_model_callback,
    before_tool_callback,
)
from .tools import create_support_ticket, search_knowledge_base

SupportTool = Callable[..., Any]
ModelFactory = Callable[[str], str | BaseLlm]
BeforeModelCallback = Callable[
    [CallbackContext, LlmRequest],
    LlmResponse | None | Awaitable[LlmResponse | None],
]
AfterModelCallback = Callable[
    [CallbackContext, LlmResponse],
    LlmResponse | None | Awaitable[LlmResponse | None],
]

_MODEL_NAME = os.getenv("GOOGLE_ADK_MODEL", "gemini-3.5-flash")
if _MODEL_NAME.startswith("ollama_chat/"):
    from google.adk.models.lite_llm import LiteLlm

    _MODEL = LiteLlm(model=_MODEL_NAME)
else:
    _MODEL = _MODEL_NAME

def build_support_agent(
    search_tool: SupportTool = search_knowledge_base,
    ticket_tool: SupportTool = create_support_ticket,
    *,
    model_factory: ModelFactory | None = None,
    before_model_callback_override: BeforeModelCallback | None = None,
    after_model_callback_override: AfterModelCallback | None = None,
) -> Agent:
    """Build the support-agent tree with injectable service tools."""
    model = model_factory(_MODEL_NAME) if model_factory else _MODEL
    before_model = before_model_callback_override or before_model_callback

    knowledge_agent = Agent(
        name="knowledge_agent",
        model=model,
        description=(
            "Answers questions about enterprise support procedures, product facts, "
            "and policies using the knowledge base."
        ),
        instruction=KNOWLEDGE_AGENT_INSTRUCTION,
        tools=[search_tool],
        before_model_callback=before_model,
        after_model_callback=after_model_callback_override,
        before_tool_callback=before_tool_callback,
    )

    escalation_agent = Agent(
        name="escalation_agent",
        model=model,
        description=(
            "Logs a local support escalation and reports configured Slack notification "
            "status when a user explicitly requests human support."
        ),
        instruction=ESCALATION_AGENT_INSTRUCTION,
        tools=[ticket_tool],
        before_model_callback=before_model,
        after_model_callback=after_model_callback_override,
        before_tool_callback=before_tool_callback,
    )

    return Agent(
        name="support_agent",
        model=model,
        description=(
            "Routes enterprise IT support questions to the appropriate specialist."
        ),
        instruction=SUPPORT_AGENT_INSTRUCTION,
        sub_agents=[knowledge_agent, escalation_agent],
        before_model_callback=before_model,
        after_model_callback=after_model_callback_override,
        before_tool_callback=before_tool_callback,
    )


root_agent = build_support_agent()
