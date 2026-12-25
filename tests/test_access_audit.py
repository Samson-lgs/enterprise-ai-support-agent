import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.access import identity, install_access


def test_ingestion_audit(monkeypatch, caplog):
    issuer = "https://example.org"
    key = "k" * 40
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", issuer)
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", key)
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "bob,alice")
    monkeypatch.setenv("SUPPORT_ADMIN_SUBJECTS", "alice")
    app = FastAPI()

    @app.post("/ingest")
    def ingest():
        return {}

    install_access(app, rag=True)
    client = TestClient(app)
    caplog.set_level(logging.INFO, logger="support.access")
    for user, status in [(None, 401), ("bob", 403), ("alice", 200)]:
        headers = {"X-Support-Gateway": key, "X-Support-Principal": identity(issuer, user)} if user else {}
        assert client.post("/ingest?token=private", headers=headers,
                           json={"body": "confidential"}).status_code == status
    events = [r.getMessage() for r in caplog.records if r.name == "support.access"]
    assert len(events) == 3
    for event, status in zip(events, (401, 403, 200)):
        assert f"route=/ingest status={status}" in event
        assert not any(v in event for v in (key, "private", "confidential", "alice", "bob"))
    assert identity(issuer, "alice") in events[-1]
