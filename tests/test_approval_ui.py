"""Verify Streamlit approval decisions across reruns."""
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize("choice", ["Approve", "Reject", "Timeout"])
def test_decision_removes_controls(monkeypatch, choice):
    import requests

    monkeypatch.delenv("ENABLE_PDF_UPLOAD", raising=False)
    chat = Mock()
    chat.json.return_value = {
        "answer": "Review this request", "session_id": "s", "turn_id": "t",
        "citations": [], "ticket_ids": [],
        "pending_approvals": [{"token": "abc", "title": "Login", "description": "Issue", "priority": "high"}],
    }
    decision = Mock()
    decision.json.return_value = (
        {"ticket_id": "SUP-123"} if choice == "Approve" else {"status": "rejected"}
    )
    post = Mock(side_effect=[chat, requests.Timeout() if choice == "Timeout" else decision])
    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py")).run()
    app.chat_input[0].set_value("Escalate").run()
    assert not app.exception
    assert post.call_count == 1
    assert "Ticket approval required" in [m.value for m in app.markdown]
    approve = choice != "Reject"
    app.button(key="approve_abc" if approve else "reject_abc").click().run()
    app.run()
    assert not app.exception
    assert post.call_count == 2
    assert post.call_args.args[0].endswith("/approval")
    assert post.call_args.kwargs["json"] == {"session_id": "s", "token": "abc", "approved": approve}
    assert not any(b.label in ("Approve", "Reject") for b in app.button)
    text = " ".join(m.value for m in app.markdown)
    expected = {"Approve": "SUP-123", "Reject": "rejected", "Timeout": "could not be confirmed"}
    assert expected[choice] in text
    assert "Ticket approval required" not in text
