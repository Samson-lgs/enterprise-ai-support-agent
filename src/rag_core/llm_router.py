"""Provider-independent OpenAI and local Ollama model routing."""

import os

from dotenv import load_dotenv

from enterprise_ai_support_agent.rag.llm import (
    ChatClient,
    LLMConfig,
    OllamaChatClient,
    OpenAIChatClient,
)
from enterprise_ai_support_agent.rag.llm import (
    build_chat_client as _build_chat_client,
)


def build_chat_client(config: LLMConfig | None = None) -> ChatClient:
    """Build the configured provider, reading defaults from a local .env file."""
    load_dotenv()
    if config is None:
        config = LLMConfig(
            provider=os.getenv("LLM_PROVIDER", "ollama"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            ollama_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    return _build_chat_client(config)


__all__ = [
    "ChatClient",
    "LLMConfig",
    "OllamaChatClient",
    "OpenAIChatClient",
    "build_chat_client",
]
