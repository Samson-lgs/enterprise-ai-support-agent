"""LLM router for OpenAI and local Ollama model backends."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.request import Request, urlopen


class ChatClient(Protocol):
    """Small provider-independent chat interface."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass(frozen=True)
class LLMConfig:
    """Configuration selected by a single provider flag."""

    provider: str = "ollama"
    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.2"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.0

    def __post_init__(self) -> None:
        provider = self.provider.strip().lower()
        if provider not in {"openai", "ollama"}:
            raise ValueError("provider must be 'openai' or 'ollama'")
        object.__setattr__(self, "provider", provider)
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")


class OpenAIChatClient:
    """Chat completion client for OpenAI models."""

    def __init__(self, model: str, temperature: float) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the 'openai' package to use the OpenAI provider") from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for the OpenAI provider")
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""


class OllamaChatClient:
    """Local Ollama chat client using Ollama's HTTP API."""

    def __init__(
        self,
        model: str,
        temperature: float,
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.base_url = base_url.rstrip("/")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}. Start Ollama and pull '{self.model}'."
            ) from exc

        message = data.get("message", {})
        content = message.get("content")
        return content.strip() if isinstance(content, str) else ""


def build_chat_client(config: LLMConfig | None = None) -> ChatClient:
    """Route to exactly one provider using the provider configuration flag."""
    cfg = config or LLMConfig()
    if cfg.provider == "openai":
        return OpenAIChatClient(model=cfg.openai_model, temperature=cfg.temperature)
    return OllamaChatClient(
        model=cfg.ollama_model,
        temperature=cfg.temperature,
        base_url=cfg.ollama_url,
    )
