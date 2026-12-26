from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from services.access import identity, install_access


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_ALERT_EMAIL_ENABLED", "0")
    monkeypatch.setenv("SUPPORT_ALERT_SLACK_ENABLED", "0")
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
    response.json.return_value["daily"] = [{"day": "2026-12-25", "denied": 1, "chats": 2, "indexed": 1, "failed": 1, "success": 50.0}]
    response.json.return_value["alerts"] = [{"metric": "denied", "count": 10, "limit": 10}]
    claims = Claims(iss="https://test.example", sub=subject, exp=4102444800)
    with patch("streamlit.user", claims), patch("requests.get", return_value=response) as get:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py")).run()
        assert not app.exception
        assert get.call_count == (2 if subject == "admin" else 0)
        assert len(app.metric) == (4 if subject == "admin" else 0)
        assert any("10 access denials" in w.value for w in app.warning) == (subject == "admin")
        assert len(app.get("download_button")) == (2 if subject == "admin" else 0)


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


def test_history(config):
    app = FastAPI()

    @app.post("/ingest")
    def ingest(value: int):
        return {}

    install_access(app, rag=True)
    client = TestClient(app)
    def headers(user):
        return {"X-Support-Gateway": "x"*40,
                "X-Support-Principal": identity("https://test.example", user)}
    admin = headers("admin")
    path = "/admin/summary?days=7"
    assert client.get(path, headers=headers("agent")).status_code == 403
    assert client.get(path, headers=admin).json()["daily"][0]["success"] is None
    client.post("/ingest?value=1", headers=admin)
    client.post("/ingest", headers=admin)
    row = client.get(path, headers=admin).json()["daily"][-1]
    assert row["success"] == 50 and row["denied"] == 1
    assert client.get("/admin/summary?days=90", headers=admin).status_code == 422


def test_chat_windows(config):
    import os
    import sqlite3
    from contextlib import closing
    from datetime import date, timedelta

    app = FastAPI()

    @app.post("/chat")
    def chat():
        return {}

    install_access(app)
    client = TestClient(app)
    headers = {"X-Support-Gateway": "x"*40,
               "X-Support-Principal": identity("https://test.example", "admin")}
    assert client.post("/chat", headers=headers).status_code == 200
    with closing(sqlite3.connect(os.environ["SUPPORT_METRICS_DB"])) as db:
        day = date.fromisoformat(db.execute("SELECT day FROM dashboard_daily WHERE metric='chats'").fetchone()[0])
        db.execute("UPDATE dashboard_daily SET day=? WHERE metric='start'",
                   ((day-timedelta(days=40)).isoformat(),))
        db.commit()
    for days in (7, 30):
        rows = client.get(f"/admin/summary?days={days}", headers=headers).json()["daily"]
        assert len(rows) == days
        assert rows[0]["day"] == (day-timedelta(days=days-1)).isoformat()
        assert rows[-1]["chats"] == 1 and sum(r["chats"] for r in rows) == 1


@pytest.mark.parametrize("days", [7, 30])
def test_downloads(days):
    import csv
    from io import BytesIO, StringIO

    from pypdf import PdfReader

    from services.reports import export_reports

    rows = [{"day": f"2026-06-{i:02}", "chats": 4, "indexed": 3, "failed": 1,
                 "denied": 2, "message": "private"} for i in range(1, days+1)]
    rows[0].update(indexed=0, failed=0)
    raw, pdf = export_reports(rows[1:], rows, days)
    data = list(csv.reader(StringIO(raw.decode("utf-8-sig"))))
    assert len(data) == days+1 and data[1][1] == data[1][-1] == ""
    assert data[-1][-1] == "75.0"
    reader = PdfReader(BytesIO(pdf))
    assert len(reader.pages) == 1
    text = reader.pages[0].extract_text()
    assert all(row["day"] in text for row in rows)
    assert "75.0" in text and "private" not in text and b"private" not in raw


def test_daily_alerts(config, monkeypatch, caplog):
    from datetime import datetime, timedelta

    from services import access

    monkeypatch.setenv("SUPPORT_ALERT_DENIED", "2")
    monkeypatch.setenv("SUPPORT_ALERT_FAILED", "2")

    def worker():
        app = FastAPI()

        @app.post("/ingest")
        def ingest(value: int):
            return {}

        install_access(app, rag=True)
        return TestClient(app)

    client = worker()
    admin = {"X-Support-Gateway": "x"*40,
             "X-Support-Principal": identity("https://test.example", "admin")}
    path = "/admin/summary?days=7"

    def alerts():
        return client.get(path, headers=admin).json()["alerts"]

    for count in (1, 2, 3):
        assert client.get(path).status_code == 401
        assert client.post("/ingest", headers=admin).status_code == 422
        assert alerts() == ([] if count < 2 else [
            {"metric": m, "count": count, "limit": 2} for m in ("denied", "failed")
        ])
        client = worker()
    assert caplog.text.count("daily_threshold") == 2

    class Tomorrow(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=1)

    monkeypatch.setattr(access, "datetime", Tomorrow)
    assert alerts() == []
