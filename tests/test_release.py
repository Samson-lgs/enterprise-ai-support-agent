from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from langchain_core.documents import Document

from enterprise_ai_support_agent.rag.vectorstore import query_vectorstore
from services.access import install_access


def test_rerank_preserves_distance_and_filter():
    store = Mock()
    general = Document(page_content="General access instructions")
    specific = Document(page_content="Recover ZTNA-42", metadata={"section": "VPN"})
    store.similarity_search_with_score.return_value = [(general, .1), (specific, .2), (specific, .3)]
    results = query_vectorstore(store, "VPN ZTNA-42", k=3, section="VPN")
    assert results == [(specific, .2), (general, .1)]
    assert store.similarity_search_with_score.call_args.kwargs["filter"] == {"section": "VPN"}


def test_production_fails_closed(monkeypatch):
    monkeypatch.setenv("SUPPORT_ENV", "production")
    monkeypatch.delenv("SUPPORT_ALLOWED_SUBJECTS", raising=False)
    with pytest.raises(ValueError, match="allowlist"):
        install_access(FastAPI())
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "employee")
    monkeypatch.delenv("SUPPORT_GATEWAY_KEY", raising=False)
    with pytest.raises(ValueError, match="GATEWAY"):
        install_access(FastAPI())


def test_minimal_probe_has_no_privileged_status(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("SUPPORT_ENV", "production")
    monkeypatch.setenv("SUPPORT_ALLOWED_SUBJECTS", "employee")
    monkeypatch.setenv("SUPPORT_OIDC_ISSUER", "https://example.org")
    monkeypatch.setenv("SUPPORT_GATEWAY_KEY", "x"*40)
    monkeypatch.setenv("SUPPORT_METRICS_DB", str(tmp_path / "test.db"))
    app = FastAPI()
    install_access(app)
    client = TestClient(app)
    assert client.get("/ready").status_code == 503
    app.state.runner = object()
    assert client.get("/ready").json() == {"ready": True}
    assert client.get("/health").status_code == 401
