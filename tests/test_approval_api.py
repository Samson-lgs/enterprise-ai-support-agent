from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import types

from services.agent_service.main import create_app


@pytest.mark.parametrize("approved", [False, True])
def test_ticket_requires_one_explicit_decision(monkeypatch, tmp_path, approved):
    log = tmp_path / "tickets.jsonl"
    monkeypatch.setenv("SUPPORT_TICKET_LOG", str(log))
    monkeypatch.setenv("SLACK_INCOMING_WEBHOOK_URL", "")
    monkeypatch.setenv("ADK_SESSION_DB_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.delenv("REDIS_URL", raising=False)

    class ProposalRunner:
        def __init__(self, agent, session_service):
            escalation = next(a for a in agent.sub_agents if a.name == "escalation_agent")
            self.propose = escalation.tools[0]

        async def run_async(self, **kwargs):
            result = await self.propose("Login issue", "Cannot sign in")
            assert result["status"] == "approval_required"
            yield SimpleNamespace(
                is_final_response=lambda: True,
                content=types.Content(role="model", parts=[types.Part(text="Please confirm")]),
            )

    def offline_client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(pytest.fail), **kwargs)

    app = create_app(runner_factory=ProposalRunner, http_client_factory=offline_client)
    with TestClient(app) as client:
        chat = client.post("/chat", json={"message": "Escalate login issue"})
        assert chat.status_code == 200, chat.text
        data = chat.json()
        assert data["ticket_ids"] == []
        proposal, = data["pending_approvals"]
        decision = {"session_id": data["session_id"], "token": proposal["token"], "approved": approved}
        for change, status in [({"session_id": "other"}, 404), ({"approved": "yes"}, 422)]:
            assert client.post("/approval", json=decision | change).status_code == status
        cookies = dict(client.cookies)
        client.cookies.clear()
        assert client.post("/approval", json=decision).status_code == 404
        assert client.post("/chat", json={"session_id": data["session_id"], "message": "Hi"}).status_code == 404
        client.cookies.update(cookies)
        assert not log.exists()
        response = client.post("/approval", json=decision)
        assert response.status_code == 200, response.text
        assert client.post("/approval", json=decision | {"approved": True}).status_code == 404
        if approved:
            record, = log.read_text().splitlines()
            assert response.json()["ticket_id"] in record
        else:
            assert response.json()["status"] == "rejected"
            assert not log.exists()


