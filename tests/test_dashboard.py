from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from services.access import identity, install_access


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_METRICS_DB", str(tmp_path / "metrics.db"))
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "x"*40)
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://test.example")
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "user,agent,admin")
    monkeypatch.setenv("SUPPORT_AGENT_SUBJECTS", "agent")
    monkeypatch.setenv("SUPPORT_ADMIN_SUBJECTS", "admin")


def test_summary(config):
    app = FastAPI()

    @app.post("/ingest")
    def ingest(value: int):
        return {}

    install_access(app, rag=True)
    client = TestClient(app)
    path = "/admin/summary"
    assert client.get(path).status_code == 401
    for subject in ("user", "agent", "admin"):
        headers = {"X-Support-Gateway": "x"*40,
                   "X-Support-Principal": identity("https://test.example", subject)}
        if subject != "admin":
            assert client.get(path, headers=headers).status_code == 403
    assert client.post("/ingest?value=1", headers=headers).status_code == 200
    assert client.post("/ingest", headers=headers).status_code == 422
    result = client.get(path, headers=headers)
    assert result.json() == {"denied": 3, "indexed": 1, "failed": 1}
    assert result.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("subject", ["admin", "user", "agent"])
def test_dashboard(config, subject):
    class Claims(dict):
        is_logged_in = True

    response = Mock()
    response.json.return_value = {"denied": 3, "indexed": 1, "failed": 2}
    claims = Claims(iss="https://test.example", sub=subject, exp=4102444800)
    with patch("streamlit.user", claims), patch("requests.get", return_value=response) as get:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py")).run()
        assert not app.exception
        assert get.call_count == (2 if subject == "admin" else 0)
        assert len(app.metric) == (4 if subject == "admin" else 0)


def test_concurrent_workers_restart_and_isolation(config, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    def worker(rag=True):
        app = FastAPI()
        install_access(app, rag=rag)
        return TestClient(app)

    path = "/admin/summary"
    clients = [worker(), worker()]

    def denied(i):
        return clients[i % 2].get(path).status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(denied, range(30))) == [401] * 30

    def count(client, issuer="https://test.example"):
        headers = {"X-Support-Gateway": "x"*40,
                   "X-Support-Principal": identity(issuer, "admin")}
        return client.get(path, headers=headers).json()["denied"]

    assert count(worker()) == 30
    assert count(worker(False)) == 0
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://other.example")
    assert count(worker(), "https://other.example") == 0
