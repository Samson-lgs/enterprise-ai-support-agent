from pathlib import Path
from unittest.mock import Mock

import pytest


def test_session_memory(monkeypatch):
    import requests
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    response = Mock()
    response.json.return_value = {"answer": "OK", "session_id": "s", "turn_id": "t", "citations": [], "ticket_ids": []}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py")).run()
    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception
    app.selectbox(key="language").select("Tamil")
    app.selectbox(key="platform").select("Windows")
    click("Save preferences")
    click("New conversation")
    app.chat_input[0].set_value("Help").run()
    assert post.call_args.kwargs["json"]["preferences"] == {"language": "Tamil", "platform": "Windows", "detail": "Auto"}
    click("Forget preferences")
    app.chat_input[0].set_value("Again").run()
    assert "preferences" not in post.call_args.kwargs["json"]
