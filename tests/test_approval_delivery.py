"""Exercise ADK routing and approval without contacting external services."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from services.agent_service.main import create_app
from services.agent_service.retries import RetryingLlm


@pytest.mark.parametrize("code", [None, 200, 503])
def test_approval_delivery(monkeypatch, tmp_path, code):
    log = tmp_path / "tickets.jsonl"
    url = "https://hooks.slack.com/services/test/only/offline"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log))
    monkeypatch.setenv("SLACK_INCOMING_WEBHOOK_URL", url)
    monkeypatch.setenv("ADK_SESSION_DB_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.delenv("REDIS_URL", raising=False)
    sent = []

    def receive(request):
        assert request.method == "POST" and str(request.url) == url
        sent.append(json.loads(request.content))
        return httpx.Response(code or 500)

    def offline_client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(receive), **kwargs)

    replies = iter([
        types.Part.from_function_call(
            name="transfer_to_agent", args={"agent_name": "escalation_agent"}
        ),
        types.Part.from_function_call(
            name="create_support_ticket",
            args={"title": "Login issue", "description": "Private detail", "priority": "high"},
        ),
        types.Part(text="Please confirm."),
    ])

    async def scripted(self, llm_request, stream=False, **kwargs):
        assert "language=Tamil" in str(llm_request.config.system_instruction)
        yield LlmResponse(content=types.Content(role="model", parts=[next(replies)]))

    monkeypatch.setattr(RetryingLlm, "generate_content_async", scripted)
    with TestClient(create_app(http_client_factory=offline_client)) as client:
        chat = client.post("/chat", json={"message": "Please escalate to human support", "preferences": {"language": "Tamil"}})
        assert chat.status_code == 200, chat.text
        data = chat.json()
        proposal, = data["pending_approvals"]
        assert not sent and not log.exists()
        decision = {"session_id": data["session_id"], "token": proposal["token"], "approved": code is not None}
        result = client.post("/approval", json=decision)
        assert result.status_code == 200, result.text
        assert client.post("/approval", json=decision).status_code == 404
        if code is None:
            assert not sent and not log.exists()
            return
        ticket = result.json()
        assert ticket["webhook_status"] == ("delivered" if code == 200 else "failed")
        record, = log.read_text().splitlines()
        assert json.loads(record)["ticket_id"] == ticket["ticket_id"]
        assert sent == [{"text": f"Support escalation {ticket['ticket_id']}\nTitle: Login issue\nPriority: high"}]

