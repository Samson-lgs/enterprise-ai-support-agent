from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.access import install_access
from services.notifications import notify


@pytest.fixture(autouse=True)
def channels(monkeypatch):
    for name, value in {"SLACK_ENABLED": "1", "EMAIL_ENABLED": "1", "SMTP_HOST": "smtp.example",
                            "SMTP_USER": "test", "SMTP_PASSWORD": "private", "FROM": "a@example.org",
                            "TO": "b@example.org", "SLACK_WEBHOOK": "https://hooks.slack.com/services/a/b/private"}.items():
        monkeypatch.setenv("SUPPORT_ALERT_" + name, value)
    with patch("services.notifications.HTTPSConnection") as web, patch("smtplib.SMTP_SSL") as mail:
        response = web.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b"ok"
        smtp = mail.return_value
        smtp.send_message.return_value = {}
        yield web, mail, smtp


def test_disabled(channels, monkeypatch):
    for name in ("EMAIL", "SLACK"):
        monkeypatch.delenv(f"SUPPORT_ALERT_{name}_ENABLED")
    notify("rag", "failed", "2026-12-25", 3)
    assert not any(mock.called for mock in channels)


def test_threshold(channels, monkeypatch, tmp_path):
    web, _mail, smtp = channels
    monkeypatch.setenv("SUPPORT_METRICS_DB", str(tmp_path / "db"))
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://test.example")
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "a"*40)
    monkeypatch.setenv("SUPPORT_ALERT_DENIED", "2")
    app = FastAPI()
    install_access(app)
    client = TestClient(app)
    for _ in range(3):
        assert client.get("/health?token=private").status_code == 401
    import os

    from services.alert_queue import run_one
    while run_one(os.environ["SUPPORT_METRICS_DB"], ("agent", "https://test.example"), lambda *a: None):
        pass
    web.return_value.request.assert_called_once()
    smtp.send_message.assert_called_once()
    for body in (web.return_value.request.call_args.args[2], smtp.send_message.call_args.args[0].get_content()):
        assert "2 access denials" in body and "private" not in body


def test_invalid_webhook_isolated(channels, monkeypatch, caplog):
    web, _mail, smtp = channels
    monkeypatch.setenv("SUPPORT_ALERT_SLACK_WEBHOOK", "https://example.org/private")
    notify("rag", "failed", "2026-12-25", 3)
    web.assert_not_called()
    smtp.send_message.assert_called_once()
    assert "failed channel=SLACK" in caplog.text


def test_failure_redaction(channels, caplog):
    web, _mail, smtp = channels
    web.side_effect = OSError("private")
    smtp.login.side_effect = OSError("private")
    notify("agent", "denied", "2026-12-25", 10)
    assert caplog.text.count("Alert delivery failed") == 2
    assert "private" not in caplog.text


def test_retry_history(channels, monkeypatch, tmp_path):
    web, _, smtp = channels
    response = web.return_value.getresponse.return_value
    response.status = 429
    response.getheader.return_value = "2"
    monkeypatch.setenv("SUPPORT_METRICS_DB", str(tmp_path / "history.db"))
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://test.example")
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "admin,user")
    monkeypatch.setenv("SUPPORT_ADMIN_SUBJECTS", "admin")
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "x"*40)
    monkeypatch.setenv("SUPPORT_ALERT_DENIED", "1")
    from services.access import identity

    def client():
        app = FastAPI()
        install_access(app)
        return TestClient(app)

    with patch("services.notifications.time.sleep") as sleep:
        assert client().get("/health").status_code == 401
        web.assert_not_called()
        from threading import Event
        done = Event()
        with client():
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(tmp_path / "history.db")) as db:
                for _ in range(100):
                    if db.execute("SELECT COUNT(*) FROM alert_attempts").fetchone()[0] == 4:
                        break
                    done.wait(0.03)
        assert sleep.call_count == 2
    smtp.send_message.assert_called_once()
    headers = {"X-Support-Gateway": "x"*40,
               "X-Support-Principal": identity("https://test.example", "admin")}
    path = "/admin/summary?days=7"
    result = client().get(path, headers=headers)
    assert "private" not in result.text
    rows = result.json()["history"]
    assert [(r["Channel"], r["Attempt"], r["Status"]) for r in rows] == [
        ("SLACK", 3, "failed"), ("SLACK", 2, "retrying"),
        ("SLACK", 1, "retrying"), ("EMAIL", 1, "accepted")]
    headers["X-Support-Principal"] = identity("https://test.example", "user")
    assert client().get(path, headers=headers).status_code == 403


def test_smtp_recovery(channels):
    import smtplib
    web, _, smtp = channels
    smtp.send_message.side_effect = [smtplib.SMTPDataError(451, b"busy"), {}]
    with patch("services.notifications.time.sleep") as sleep:
        notify("agent", "denied", "2026-12-25", 10)
    sleep.assert_called_once_with(1)
    assert smtp.send_message.call_count == 2
    web.return_value.request.assert_called_once()


def test_queue_racing_workers(channels, tmp_path):
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    from services.alert_queue import enqueue, initialize, run_one

    path = tmp_path / "queue.db"
    scope = ("rag", "https://test.example")
    with closing(sqlite3.connect(path)) as conn, conn:
        initialize(conn)
        for _ in range(2):
            enqueue(conn, scope, "failed", "2026-12-25", 3)
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(lambda _: run_one(path, scope, lambda *a: None), range(12))) == 2
    channels[0].return_value.request.assert_called_once()
    channels[2].send_message.assert_called_once()


def test_slow_provider_does_not_block_response(channels, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    monkeypatch.setenv("SUPPORT_METRICS_DB", str(tmp_path / "queue.db"))
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://test.example")
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "x"*40)
    monkeypatch.setenv("SUPPORT_ALERT_DENIED", "1")
    started, release = Event(), Event()

    def slow(message):
        started.set()
        release.wait(8)
        return {}

    channels[2].send_message.side_effect = slow
    app = FastAPI()
    install_access(app)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        response = pool.submit(client.get, "/health")
        try:
            assert started.wait(4)
            assert response.result(timeout=1).status_code == 401
            assert client.get("/health").status_code == 401
        finally:
            release.set()


def test_manual_recovery(channels, monkeypatch, tmp_path):
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    from services.access import identity

    db = tmp_path / "recovery.db"
    issuer = "https://test.example"
    monkeypatch.setenv("SUPPORT_METRICS_DB", str(db))
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", issuer)
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "first,second,user")
    monkeypatch.setenv("SUPPORT_ADMIN_SUBJECTS", "first,second")
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "x"*40)
    app = FastAPI()
    install_access(app)
    client = TestClient(app)
    with closing(sqlite3.connect(db)) as conn, conn:
        for state in ("rejected", "unknown", "accepted", "sending", "failed"):
            conn.execute("""INSERT INTO alert_jobs(service,issuer,channel,metric,day,amount,state)
                VALUES ('agent',?,'EMAIL','denied',?,10,?)""", (issuer, state, state))

    def headers(user):
        return {"X-Support-Gateway": "x"*40, "X-Support-Principal": identity(issuer, user)}

    def retry(user, job=1):
        return client.post(f"/admin/recover/{job}?confirmed=true", headers=headers(user)).status_code

    assert retry("user") == 403
    assert client.post("/admin/recover/1", headers=headers("first")).status_code == 422
    for job in range(2, 6):
        assert retry("first", job) == 409
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(retry, ("first", "second"))) == [202, 409]
    data = client.get("/admin/summary?days=7", headers=headers("first")).json()
    assert not data["recovery"] and len(data["recoveries"]) == 1
    assert data["recoveries"][0]["Admin ID"] in {identity(issuer, u)[:12] for u in ("first","second")}
    assert data["recoveries"][0]["State"] == "pending"
    assert not channels[0].called and not channels[1].called
