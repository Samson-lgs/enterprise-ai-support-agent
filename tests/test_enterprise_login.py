from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from services.agent_service.main import create_app


@pytest.fixture
def enterprise(monkeypatch):
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "employee")
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "g" * 40)


def test_gateway(enterprise, monkeypatch):
    client = TestClient(create_app())
    for route in ("/chat", "/approval", "/feedback"):
        assert client.post(route, json={}).status_code == 401
    from services.access import identity
    headers = {"X-Support-Gateway": "g" * 40}
    assert client.post("/chat", headers=headers, json={}).status_code == 403
    headers["X-Support-Principal"] = identity("https://id.example", "employee")
    assert client.post("/chat", headers=headers, json={}).status_code == 422
    monkeypatch.delenv("SUPPORT_GATEWAY_KEY")
    with pytest.raises(ValueError):
        create_app()


@pytest.mark.parametrize("changes, permitted", [
    ({}, True), ({"sub": "other"}, False), ({"iss": "https://other.example"}, False),
    ({"exp": 1}, False), ({"is_logged_in": False}, False),
])
def test_access(enterprise, changes, permitted):
    class Claims(dict):
        __getattr__ = dict.__getitem__

    claims = Claims(is_logged_in=True, sub="employee", iss="https://id.example", exp=4102444800)
    claims.update(changes)
    with patch("streamlit.user", claims):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py")).run()
        assert not app.exception
        assert bool(app.chat_input) == permitted


@pytest.mark.parametrize("subject,health,ingest", [
    ("employee", 403, 403), ("support", 200, 403),
    ("admin", 200, 422), ("outsider", 403, 403),
])
def test_service_roles(enterprise, monkeypatch, subject, health, ingest):
    from services.access import identity
    from services.rag_service.main import create_app as rag_app

    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "employee,support,admin")
    monkeypatch.setenv("SUPPORT_AGENT_SUBJECTS", "support")
    monkeypatch.setenv("SUPPORT_ADMIN_SUBJECTS", "admin,outsider")
    app = rag_app()
    app.state.vectorstore = None
    client = TestClient(app)
    headers = {"X-Support-Gateway": "g" * 40, "X-Role": "Admin",
               "X-Support-Principal": identity("https://id.example", subject)}
    assert client.get("/health", headers=headers).status_code == health
    assert client.post("/ingest", json={}, headers=headers).status_code == ingest
    assert client.post("/ingest", json={}).status_code == 401
    assert client.post("/retrieve", json={}).status_code == 401
    assert client.post("/retrieve", json={}, headers={"X-Support-Gateway": "g" * 40}).status_code == 422
    agent = TestClient(create_app())
    expected = 403 if subject == "outsider" else 422
    assert agent.post("/chat", headers=headers, json={}).status_code == expected


@pytest.mark.parametrize("role,show_status,show_upload", [
    ("USER", False, False), ("AGENT", True, False), ("ADMIN", True, True),
])
def test_role_controls(enterprise, monkeypatch, role, show_status, show_upload):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ui"))
    monkeypatch.setenv("ENABLE_PDF_UPLOAD", "1")
    if role != "USER":
        monkeypatch.setenv(f"SUPPORT_{role}_SUBJECTS", "employee")

    class Claims(dict):
        is_logged_in = True

    claims = Claims(sub="employee", iss="https://id.example", exp=4102444800)
    with patch("streamlit.user", claims):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py")).run()
        assert not app.exception
        assert any(b.label == "Check service status" for b in app.button) == show_status
        assert any("PDF" in panel.label for panel in app.expander) == show_upload
