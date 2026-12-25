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
    headers = {"X-Support-Gateway": "g" * 40}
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
