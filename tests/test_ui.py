"""Streamlit chat and feedback UI tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("streamlit")

import requests
from streamlit.testing.v1 import AppTest


def test_unreachable_local_agent_shows_configuration_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_SERVICE_URL", "http://127.0.0.1:8002")

    with patch(
        "requests.post",
        side_effect=requests.ConnectionError("connection refused"),
    ):
        app = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "ui" / "app.py"
        ).run()
        app.chat_input[0].set_value("Hi").run()

    assert not app.exception
    assert "Deploy the Agent and RAG APIs" in app.info[0].value
    assert "AGENT_SERVICE_URL" in app.error[0].value
    assert "HTTPConnectionPool" not in app.error[0].value


def test_chat_displays_sources_and_tickets_and_submits_feedback() -> None:
    chat_response = Mock()
    chat_response.json.return_value = {
        "session_id": "session-1",
        "turn_id": "turn-1",
        "answer": "Example answer",
        "citations": [
            {
                "source_filename": "policy.md",
                "section": "Access",
                "chunk_id": "policy.md::c0",
            }
        ],
        "ticket_ids": ["SUP-123"],
    }

    with patch("requests.post", side_effect=[chat_response, Mock()]) as post:
        app = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "ui" / "app.py"
        ).run()
        app.chat_input[0].set_value("How do I sign in?").run()

        assert not app.exception
        assert len(app.expander) == 1
        assert app.success[0].value == "Escalation ticket: SUP-123"
        assert app.session_state["messages"][1]["citations"][0]["source_filename"] == (
            "policy.md"
        )
        assert len(app.feedback) == 1

        app.feedback[0].set_value(1).run()

    assert not app.exception
    assert post.call_args_list[0].kwargs["json"] == {
        "message": "How do I sign in?"
    }
    assert post.call_args_list[1].args[0].endswith("/feedback")
    assert post.call_args_list[1].kwargs["json"] == {
        "session_id": "session-1",
        "turn_id": "turn-1",
        "rating": "up",
    }


def test_quick_start_sends_selected_prompt() -> None:
    chat_response = Mock()
    chat_response.json.return_value = {
        "session_id": "session-quick",
        "turn_id": "turn-quick",
        "answer": "Example answer",
        "citations": [],
        "ticket_ids": [],
    }

    with patch("requests.post", return_value=chat_response) as post:
        app = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "ui" / "app.py"
        ).run()
        app.button[0].click().run()

    assert not app.exception
    assert post.call_args.kwargs["json"] == {
        "message": "Which identity providers does NovaCloud support?"
    }
    assert app.session_state["messages"][0]["content"] == (
        "Which identity providers does NovaCloud support?"
    )
